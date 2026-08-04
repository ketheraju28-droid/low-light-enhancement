import os
import sys
import glob
import argparse

import numpy as np
import cv2
from scipy.ndimage import uniform_filter, gaussian_filter


# --------------------------------------------------------------------------
# Utility
# --------------------------------------------------------------------------

def clip(x, lo, hi):
    return np.clip(x, lo, hi)


def to_gray(img_float):
    """Rec.601 luma from a float RGB image in [0, 1]."""
    return (0.299 * img_float[..., 0] +
            0.587 * img_float[..., 1] +
            0.114 * img_float[..., 2])


def sobel_mag(gray):
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    return gx, gy, np.sqrt(gx ** 2 + gy ** 2)


def laplacian(gray):
    return cv2.Laplacian(gray, cv2.CV_64F, ksize=3)


# --------------------------------------------------------------------------
# Guided image filter (He et al. 2013) -- O(N), box-filter implementation
# --------------------------------------------------------------------------

def guided_filter(guide, src, radius, eps):
    """Single-channel guided filter. guide and src are float images."""
    r = radius
    mean_I = uniform_filter(guide, r)
    mean_p = uniform_filter(src, r)
    mean_Ip = uniform_filter(guide * src, r)
    cov_Ip = mean_Ip - mean_I * mean_p

    mean_II = uniform_filter(guide * guide, r)
    var_I = mean_II - mean_I * mean_I

    a = cov_Ip / (var_I + eps)
    b = mean_p - a * mean_I

    mean_a = uniform_filter(a, r)
    mean_b = uniform_filter(b, r)

    return mean_a * guide + mean_b


# --------------------------------------------------------------------------
# The nine-stage pipeline
# --------------------------------------------------------------------------

class AdvancedISPPipeline:
    """Spatially adaptive, training-free low-light ISP pipeline."""

    def __init__(self, eps=1e-6, verbose=False):
        self.eps = eps
        self.verbose = verbose
        self.debug = {}

    def _log(self, msg):
        if self.verbose:
            print(f"[ISP] {msg}")

    # ---- S1 -------------------------------------------------------------
    def stage1_normalise(self, raw_bgr_uint8):
        I1 = raw_bgr_uint8.astype(np.float64) / 255.0
        return clip(I1, 0.0, 1.0)

    # ---- S2 -------------------------------------------------------------
    def stage2_white_balance(self, I1):
        # Per-channel gray-world white balance (BGR order from OpenCV)
        mu = I1.reshape(-1, 3).mean(axis=0)
        mu_overall = mu.mean()
        gains = clip(mu_overall / (mu + self.eps), 0.5, 3.0)
        I2 = I1 * gains[np.newaxis, np.newaxis, :]
        return clip(I2, 0.0, 1.0), gains

    # ---- Scene-adaptive parameter derivation -----------------------------
    def scene_params(self, I2):
        gray = to_gray(I2)
        mu_I = gray.mean()
        var_I = gray.var()
        _, _, mag = sobel_mag(gray)
        mag_norm = mag / (mag.max() + self.eps)
        edge_density = float((mag_norm > 0.05).mean())

        d = float(clip(1 - mu_I / 0.30, 0, 1))
        n_w = float(clip(np.sqrt(var_I) / 0.04, 0, 1))
        f_w = float(clip(1 - edge_density / 0.10, 0, 1))
        return d, n_w, f_w, mu_I, var_I

    # ---- S3 -------------------------------------------------------------
    def stage3_boost(self, I2, d):
        mu_c = I2.mean()
        alpha_max = 1 + 4 * d
        if mu_c < 0.05:
            # two-pass adaptive gain, each capped at 0.55 * alpha_max
            cap = 0.55 * alpha_max
            target1 = 0.15
            g1 = clip(target1 / (mu_c + self.eps), 1.0, cap)
            Ia = clip(I2 * g1, 0, 1)
            mu_a = Ia.mean()
            target2 = 0.25
            g2 = clip(target2 / (mu_a + self.eps), 1.0, cap)
            I3 = clip(Ia * g2, 0, 1)
        else:
            target = 0.25
            g = clip(target / (mu_c + self.eps), 1.0, alpha_max)
            I3 = clip(I2 * g, 0, 1)
        return I3

    # ---- Composite noise model (Eq. 22) & edge map -----------------------
    def compute_edge_and_noise(self, I3):
        gray = to_gray(I3)
        mu_I = gray.mean()
        var_I = gray.var()

        # --- Edge strength map E(x, y) — Eq. 11 ---
        gx, gy, sobel_m = sobel_mag(gray)
        lap = np.abs(laplacian(gray))
        E_raw = 0.7 * sobel_m + 0.3 * lap
        E = E_raw / (E_raw.max() + self.eps)

        # --- Physical noise component N_phys — Eqs. 4-7 ---
        alpha_shot = 0.004 + 0.012 * (1 - mu_I)
        beta_read = max(var_I * 0.5, 2e-5)
        N_phys_raw = np.sqrt(np.maximum(alpha_shot * gray + beta_read, 0))
        N_phys = N_phys_raw / (N_phys_raw.max() + self.eps)

        # --- Local variance component N_loc — Eqs. 8-9 ---
        mu5 = uniform_filter(gray, 5)
        local_var = uniform_filter((gray - mu5) ** 2, 5)
        N_loc_raw = np.sqrt(np.maximum(local_var, 0))
        N_loc = N_loc_raw / (N_loc_raw.max() + self.eps)

        # --- Composite noise map N(x,y) — Eq. 22 ---
        N = 0.5 * N_phys + 0.5 * N_loc

        self.debug.update(dict(E=E, N=N, N_phys=N_phys, N_loc=N_loc,
                                alpha_shot=alpha_shot, beta_read=beta_read))
        return E, N

    # ---- S4 -------------------------------------------------------------
    def stage4_denoise(self, I3, E, N, d, n_w, f_w):
        lam_d = float(clip(0.30 * d * n_w + 0.05 * n_w, 0.01, 0.55))
        beta = clip(lam_d * N * (1 - np.sqrt(clip(E, 0, 1))), 0.0, 0.55)

        r_gf = int(clip(3 + round(6 * f_w * n_w), 3, 12))
        eps_gf = 0.004 + 0.025 * n_w

        gray_guide = to_gray(I3)
        I4 = np.zeros_like(I3)
        for c in range(3):
            smoothed = guided_filter(gray_guide, I3[..., c], r_gf, eps_gf)
            I4[..., c] = clip(beta * smoothed + (1 - beta) * I3[..., c], 0, 1)

        self.debug["beta"] = beta
        self.debug["r_gf"] = r_gf
        return I4

    # ---- S5 -------------------------------------------------------------
    def stage5_detail_enhancement(self, I4, E, d):
        # sigmoid edge mask M(x,y) — Eq. 14
        M = 1.0 / (1.0 + np.exp(-12 * (E - 0.20)))
        A = [0.6 * d, 0.4 * d, 0.2 * d]  # per-level amplification

        out = np.zeros_like(I4)
        for c in range(3):
            ch = I4[..., c]
            g0 = ch.copy()
            g1 = cv2.pyrDown(g0)
            g2 = cv2.pyrDown(g1)
            g3 = cv2.pyrDown(g2)

            u1 = cv2.pyrUp(g1, dstsize=(g0.shape[1], g0.shape[0]))
            u2 = cv2.pyrUp(g2, dstsize=(g1.shape[1], g1.shape[0]))
            u3 = cv2.pyrUp(g3, dstsize=(g2.shape[1], g2.shape[0]))

            lap0 = g0 - u1
            lap1 = g1 - u2
            lap2 = g2 - u3

            lap0_enh = lap0 * (1 + A[0] * M)
            lap1_up = cv2.resize(lap1 * (1 + A[1]), (lap0.shape[1], lap0.shape[0]))
            lap2_up = cv2.resize(lap2 * (1 + A[2]), (lap0.shape[1], lap0.shape[0]))

            recon = g3
            recon = cv2.pyrUp(recon, dstsize=(g2.shape[1], g2.shape[0])) + lap2 * (1 + A[2])
            recon = cv2.pyrUp(recon, dstsize=(g1.shape[1], g1.shape[0])) + lap1 * (1 + A[1])
            recon = cv2.pyrUp(recon, dstsize=(g0.shape[1], g0.shape[0])) + lap0_enh

            out[..., c] = clip(recon, 0, 1)

        self.debug["M"] = M
        return out

    # ---- S6 -------------------------------------------------------------
    def stage6_wb_refine(self, I5):
        mu = I5.reshape(-1, 3).mean(axis=0)
        mu_overall = mu.mean()
        g_prime = clip(mu_overall / (mu + self.eps), 0.85, 1.15)
        I6 = clip(I5 * g_prime[np.newaxis, np.newaxis, :], 0, 1)
        return I6

    # ---- S7 -------------------------------------------------------------
    def stage7_clahe(self, I6, N):
        N_bar = float(N.mean())
        c_clip = float(clip(3 * (1 - 0.4 * N_bar) / 100.0, 0.002, 0.012))

        lab = cv2.cvtColor((I6 * 255).astype(np.uint8), cv2.COLOR_BGR2LAB)
        L, A, B = cv2.split(lab)

        clip_limit = max(c_clip * 255.0, 0.1)
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
        L_eq = clahe.apply(L)

        lab_eq = cv2.merge([L_eq, A, B])
        I7 = cv2.cvtColor(lab_eq, cv2.COLOR_LAB2BGR).astype(np.float64) / 255.0
        return clip(I7, 0, 1)

    # ---- S8 -------------------------------------------------------------
    def stage8_gamma_encode(self, I7):
        lo_mask = I7 <= 0.0031308
        I8 = np.where(lo_mask, 12.92 * I7, 1.055 * np.power(np.maximum(I7, 1e-12), 1 / 2.4) - 0.055)
        return clip(I8, 0, 1)

    # ---- S9 -------------------------------------------------------------
    def stage9_sharpen(self, I8, E, lambda_s=0.6, sigma=1.0):
        M9 = clip(2 * E, 0, 1)
        out = np.zeros_like(I8)
        for c in range(3):
            ch = I8[..., c]
            blurred = gaussian_filter(ch, sigma=sigma)
            detail = ch - blurred
            out[..., c] = clip(ch + lambda_s * M9 * detail, 0, 1)
        return out

    # ---- Full pipeline ----------------------------------------------------
    def process(self, raw_bgr_uint8):
        self._log("S1 Normalise")
        I1 = self.stage1_normalise(raw_bgr_uint8)

        self._log("S2 White balance")
        I2, wb_gains = self.stage2_white_balance(I1)

        d, n_w, f_w, mu_I, var_I = self.scene_params(I2)
        self._log(f"Scene params: d={d:.3f} n_w={n_w:.3f} f_w={f_w:.3f}")

        self._log("S3 Boost")
        I3 = self.stage3_boost(I2, d)

        self._log("S4 Compute E, N + Denoise")
        E, N = self.compute_edge_and_noise(I3)
        I4 = self.stage4_denoise(I3, E, N, d, n_w, f_w)

        self._log("S5 Detail enhancement")
        I5 = self.stage5_detail_enhancement(I4, E, d)

        self._log("S6 WB refine")
        I6 = self.stage6_wb_refine(I5)

        self._log("S7 CLAHE")
        I7 = self.stage7_clahe(I6, N)

        self._log("S8 Gamma encode")
        I8 = self.stage8_gamma_encode(I7)

        self._log("S9 Sharpen")
        I9 = self.stage9_sharpen(I8, E)

        out_uint8 = (clip(I9, 0, 1) * 255).astype(np.uint8)
        return out_uint8


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def enhance_image_file(path_in, path_out, verbose=False):
    img = cv2.imread(path_in, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Could not read image: {path_in}")
    pipeline = AdvancedISPPipeline(verbose=verbose)
    result = pipeline.process(img)
    os.makedirs(os.path.dirname(path_out) or ".", exist_ok=True)
    cv2.imwrite(path_out, result)
    return path_out


def _running_in_colab():
    try:
        import google.colab  # noqa: F401
        return True
    except Exception:
        return False


def upload_and_enhance(output_dir="enhanced_output", verbose=True, show=True):
    """
    Colab/Jupyter-friendly entry point: pops up a file picker, uploads one
    or more images, runs the enhancement pipeline on each, saves the
    results, and (optionally) displays before/after side by side.

    Works in:
      - Google Colab: uses the native upload widget (google.colab.files.upload)
      - Plain Jupyter/other notebooks: uses an ipywidgets file-upload widget
        if available, otherwise asks for a local file path.

    Returns a list of output file paths.
    """
    os.makedirs(output_dir, exist_ok=True)
    uploaded_paths = []

    if _running_in_colab():
        from google.colab import files
        print("Choose one or more low-light images to enhance...")
        uploaded = files.upload()
        uploaded_paths = list(uploaded.keys())
        if uploaded_paths:
            print("\nFiles received:")
            for p in uploaded_paths:
                print(f"  - {p}  ({os.path.getsize(p)} bytes)")
            print(
                "\n(If a name has a '(1)' suffix, e.g. 'photo (1).png', that's "
                "Colab avoiding a filename clash with a file already uploaded "
                "in this session — it's still the file you just picked.)\n"
            )
    else:
        try:
            import ipywidgets as widgets
            from IPython.display import display

            uploader = widgets.FileUpload(accept="image/*", multiple=True)
            display(uploader)
            print("Select file(s) above, then re-run this cell to continue "
                  "(or call upload_and_enhance() again after selecting).")
            if not uploader.value:
                return []
            for name, item in uploader.value.items():
                path = os.path.join(output_dir, f"_upload_{name}")
                with open(path, "wb") as f:
                    f.write(item["content"])
                uploaded_paths.append(path)
        except ImportError:
            path = input("Enter the path to a local image file: ").strip()
            if not path or not os.path.isfile(path):
                print(f"File not found: {path}")
                return []
            uploaded_paths = [path]

    if not uploaded_paths:
        print("No files were uploaded.")
        return []

    results = []
    for path in uploaded_paths:
        base = os.path.splitext(os.path.basename(path))[0]
        out_path = os.path.join(output_dir, f"{base}_enhanced.png")
        print(f"Enhancing {path} -> {out_path}")
        enhance_image_file(path, out_path, verbose=verbose)
        results.append(out_path)

        if show:
            try:
                import matplotlib.pyplot as plt
                orig = cv2.imread(path)
                enh = cv2.imread(out_path)
                fig, axes = plt.subplots(1, 2, figsize=(12, 6))
                axes[0].imshow(cv2.cvtColor(orig, cv2.COLOR_BGR2RGB))
                axes[0].set_title("Original")
                axes[0].axis("off")
                axes[1].imshow(cv2.cvtColor(enh, cv2.COLOR_BGR2RGB))
                axes[1].set_title("Enhanced")
                axes[1].axis("off")
                plt.tight_layout()
                plt.show()
            except Exception as e:
                print(f"(Could not display preview: {e})")

    print(f"\nDone. {len(results)} image(s) enhanced and saved in '{output_dir}/'.")
    return results


def _running_in_notebook():
    """Detect Jupyter/Colab/IPython kernels, where sys.argv is the kernel's
    own launcher args (e.g. colab_kernel_launcher.py -f ...), not ours."""
    try:
        from IPython import get_ipython
        return get_ipython() is not None
    except Exception:
        return False


def main(argv=None):
    parser = argparse.ArgumentParser(description="Advanced ISP low-light enhancement pipeline")
    parser.add_argument("input", help="Input image file or directory")
    parser.add_argument("-o", "--output", required=True, help="Output image file or directory")
    parser.add_argument("-v", "--verbose", action="store_true", help="Print per-stage progress")

    # In Colab/Jupyter, sys.argv belongs to the kernel launcher, not this
    # script, so parsing it raises a confusing argparse/IPython traceback.
    if argv is None and _running_in_notebook():
        print(
            "Detected a notebook/Colab environment — command-line arguments "
            "are not read here.\n\n"
            "Easiest option — pop up a file picker, upload, enhance, and "
            "preview in one call:\n\n"
            "    from low_light_isp import upload_and_enhance\n"
            "    upload_and_enhance()\n\n"
            "Or call the pipeline directly on a file you already have:\n\n"
            "    from low_light_isp import enhance_image_file\n"
            "    enhance_image_file('input.jpg', 'output.jpg', verbose=True)\n\n"
            "Or for a whole folder:\n\n"
            "    import glob, os\n"
            "    os.makedirs('output_dir', exist_ok=True)\n"
            "    for f in glob.glob('input_dir/*.png'):\n"
            "        enhance_image_file(f, os.path.join('output_dir', os.path.basename(f)))\n"
        )
        return

    args = parser.parse_args(argv)

    if os.path.isdir(args.input):
        os.makedirs(args.output, exist_ok=True)
        exts = ("*.jpg", "*.jpeg", "*.png", "*.bmp")
        files = []
        for e in exts:
            files.extend(glob.glob(os.path.join(args.input, e)))
        if not files:
            print(f"No images found in {args.input}")
            sys.exit(1)
        for f in sorted(files):
            out_path = os.path.join(args.output, os.path.basename(f))
            print(f"Processing {f} -> {out_path}")
            enhance_image_file(f, out_path, verbose=args.verbose)
        print(f"Done. {len(files)} image(s) processed.")
    else:
        enhance_image_file(args.input, args.output, verbose=args.verbose)
        print(f"Done. Saved to {args.output}")


if __name__ == "__main__":
    upload_and_enhance()
