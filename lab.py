import re
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import sys
from sklearn.datasets import load_sample_image

if "IPython" in sys.modules:
    from IPython.display import display
else:
    def display(figure):
        pass

STUDENT_NAME = "Mustak Ahamed Sk"
STUDENT_CODE = "BWU/BCA/23/762"
MAX_SIDE = 1200

# Set UPLOAD to True in Colab to use a personal photograph.
UPLOAD = False
if UPLOAD:
    from google.colab import files
    uploaded = files.upload()
    if not uploaded:
        raise ValueError("Choose a PNG or JPEG.")
    image_filename = next(iter(uploaded))
    image_bgr = cv2.imdecode(np.frombuffer(uploaded[image_filename], np.uint8), 1)
elif __name__ == "__main__" and "IPython" not in sys.modules and len(sys.argv) > 1:
    image_filename = Path(sys.argv[1]).name
    image_bgr = cv2.imread(sys.argv[1])
else:
    image_filename = "flower.jpg (scikit-learn)"
    image_bgr = cv2.cvtColor(load_sample_image("flower.jpg"), cv2.COLOR_RGB2BGR)
if image_bgr is None:
    raise ValueError("The uploaded file could not be read as a color image. Try a JPG or PNG.")

original_height, original_width = image_bgr.shape[:2]
resized_for_report = max(original_height, original_width) > MAX_SIDE
if resized_for_report:
    scale = MAX_SIDE / max(original_height, original_width)
    new_size = (max(1, round(original_width * scale)), max(1, round(original_height * scale)))
    image_bgr = cv2.resize(image_bgr, new_size, interpolation=cv2.INTER_AREA)

height, width = image_bgr.shape[:2]
if min(height, width) < 3:
    raise ValueError("Please use an image at least 3 pixels wide and 3 pixels tall.")

image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

safe_name = re.sub(r"[^A-Za-z0-9]+", "_", STUDENT_NAME).strip("_")
safe_code = re.sub(r"[^A-Za-z0-9]+", "_", STUDENT_CODE).strip("_")
pdf_filename = f"{safe_name}_{safe_code}_Image_Processing_Lab_Results.pdf"

assignment_titles = [
    "Display and Grayscale Conversion",
    "Brightness and Contrast Adjustment",
    "Binarization and Inverse Binarization",
    "Image Histogram and Histogram Equalization",
    "Linear and Nonlinear Spatial Filtering",
    "Edge Detection and Image Sharpening",
    "Smoothing and Blurring Filters",
    "DCT and DFT Transforms",
    "Frequency-Domain Filtering",
    "RGB Image and Color Channels",
    "RGB to CMYK and HSI Conversion",
    "Watershed Image Segmentation",
]

# Shared figure helpers keep the student details on every result page.
def new_page(assignment_number, title, rows=1, cols=2, figsize=(11.69, 8.27)):
    fig, axes = plt.subplots(rows, cols, figsize=figsize)
    fig.suptitle(f"Assignment {assignment_number}: {title}", y=0.975,
                 fontsize=16, fontweight="bold")
    fig.text(0.5, 0.928, f"Student: {STUDENT_NAME}    |    Student Code: {STUDENT_CODE}",
             ha="center", va="center", fontsize=10)
    fig.subplots_adjust(left=0.035, right=0.965, bottom=0.105, top=0.885,
                        wspace=0.20, hspace=0.42)
    return fig, np.asarray(axes, dtype=object).reshape(-1)


def show_image(ax, image, title, cmap=None):
    if cmap:
        ax.imshow(image, cmap=cmap)
    else:
        ax.imshow(image)
    ax.set_title(title, fontsize=11)
    ax.axis("off")


def finish_page(fig, assignment_number, method_note):
    page_note = f"Method: {method_note}"
    if resized_for_report:
        page_note += f" | Input resized from {original_width}x{original_height} to {width}x{height} px"
    fig.text(0.5, 0.058, page_note, ha="center", va="center", fontsize=8, wrap=True)
    fig.text(0.5, 0.025,
             f"{STUDENT_NAME} | {STUDENT_CODE} | Assignment {assignment_number} of 12",
             ha="center", va="center", fontsize=8, color="#444444")
    pdf.savefig(fig, dpi=120)
    display(fig)
    plt.close(fig)


with PdfPages(pdf_filename) as pdf:
    # Cover page
    cover = plt.figure(figsize=(11.69, 8.27))
    cover.add_axes([0, 0, 1, 1]).axis("off")
    cover.text(0.5, 0.86, "IMAGE PROCESSING LAB", ha="center", va="center",
               fontsize=25, fontweight="bold", color="#18324b")
    cover.text(0.5, 0.79, "Assignment Results Report", ha="center", va="center", fontsize=18)
    cover.text(0.5, 0.68, f"Student: {STUDENT_NAME}", ha="center", fontsize=14)
    cover.text(0.5, 0.63, f"Student Code: {STUDENT_CODE}", ha="center", fontsize=14)
    cover.text(0.5, 0.56, f"Source image: {image_filename}", ha="center", fontsize=10)
    cover.text(0.5, 0.51, f"Report generated: {datetime.now().strftime('%d %B %Y, %H:%M')}",
               ha="center", fontsize=10)
    cover.text(0.09, 0.42, "Assignments included", fontsize=12, fontweight="bold")
    for index, title in enumerate(assignment_titles):
        column = index // 6
        row = index % 6
        cover.text(0.09 + column * 0.46, 0.36 - row * 0.047,
                   f"{index + 1}. {title}", fontsize=9.2, wrap=True)
    cover.text(0.5, 0.055, "All result figures are labeled with the student name and code.",
               ha="center", fontsize=9, color="#444444")
    pdf.savefig(cover, dpi=120)
    display(cover)
    plt.close(cover)

    # 1. Display original and grayscale image
    fig, ax = new_page(1, assignment_titles[0])
    show_image(ax[0], image_rgb, "Original RGB Image")
    show_image(ax[1], gray, "Grayscale Image", "gray")
    finish_page(fig, 1, "Convert the input image to grayscale with OpenCV.")

    # 2. Brightness and contrast
    bright_contrast = cv2.convertScaleAbs(image_rgb, alpha=1.5, beta=50)
    fig, ax = new_page(2, assignment_titles[1])
    show_image(ax[0], image_rgb, "Original Image")
    show_image(ax[1], bright_contrast, "Brightness + Contrast")
    finish_page(fig, 2, "cv2.convertScaleAbs with alpha=1.5 and beta=50.")

    # 3. Binary and inverse binary thresholding
    _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
    _, inverse_binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY_INV)
    fig, ax = new_page(3, assignment_titles[2], cols=3)
    show_image(ax[0], gray, "Original Grayscale", "gray")
    show_image(ax[1], binary, "Binarization (threshold 127)", "gray")
    show_image(ax[2], inverse_binary, "Inverse Binarization", "gray")
    finish_page(fig, 3, "Apply binary and inverse binary thresholding at intensity 127.")

    # 4. Histograms and histogram equalization
    equalized = cv2.equalizeHist(gray)
    hist_original = cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel()
    hist_equalized = cv2.calcHist([equalized], [0], None, [256], [0, 256]).ravel()
    fig, ax = new_page(4, assignment_titles[3], rows=2, cols=2)
    show_image(ax[0], gray, "Original Grayscale", "gray")
    ax[1].plot(hist_original, color="#305f9b", linewidth=1)
    ax[1].set_title("Original Histogram")
    ax[1].set_xlim(0, 255)
    ax[1].set_xlabel("Intensity")
    ax[1].set_ylabel("Pixel count")
    show_image(ax[2], equalized, "Histogram-Equalized Image", "gray")
    ax[3].plot(hist_equalized, color="#c55a35", linewidth=1)
    ax[3].set_title("Equalized Histogram")
    ax[3].set_xlim(0, 255)
    ax[3].set_xlabel("Intensity")
    ax[3].set_ylabel("Pixel count")
    finish_page(fig, 4, "Compare grayscale histograms before and after cv2.equalizeHist.")

    # 5. Linear and nonlinear spatial filtering
    linear_filter = cv2.blur(gray, (3, 3))
    nonlinear_filter = cv2.medianBlur(gray, 3)
    fig, ax = new_page(5, assignment_titles[4], cols=3)
    show_image(ax[0], gray, "Original Grayscale", "gray")
    show_image(ax[1], linear_filter, "Linear: 3x3 Averaging", "gray")
    show_image(ax[2], nonlinear_filter, "Nonlinear: 3x3 Median", "gray")
    finish_page(fig, 5, "Compare a 3x3 averaging filter with a 3x3 median filter.")

    # 6. Edge detection and sharpening
    gray_f = gray.astype(np.float32)
    sobel_x = cv2.Sobel(gray_f, cv2.CV_32F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray_f, cv2.CV_32F, 0, 1, ksize=3)
    sobel = cv2.convertScaleAbs(cv2.magnitude(sobel_x, sobel_y))
    prewitt_x_kernel = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], np.float32)
    prewitt_y_kernel = np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]], np.float32)
    prewitt_x = cv2.filter2D(gray_f, cv2.CV_32F, prewitt_x_kernel)
    prewitt_y = cv2.filter2D(gray_f, cv2.CV_32F, prewitt_y_kernel)
    prewitt = cv2.convertScaleAbs(cv2.magnitude(prewitt_x, prewitt_y))
    laplacian = cv2.Laplacian(gray_f, cv2.CV_32F)
    laplacian_edges = cv2.convertScaleAbs(laplacian)
    canny = cv2.Canny(gray, 100, 200)
    laplacian_sharp = np.clip(gray_f - laplacian, 0, 255).astype(np.uint8)
    blurred_for_sharp = cv2.GaussianBlur(gray, (5, 5), 1.0)
    gaussian_sharp = cv2.addWeighted(gray, 2.5, blurred_for_sharp, -1.5, 0)
    edge_images = [gray, sobel, prewitt, laplacian_edges, canny, laplacian_sharp, gaussian_sharp]
    edge_titles = ["Original", "Sobel", "Prewitt", "Laplacian Edges", "Canny", "Laplacian Sharpened", "Gaussian Unsharp Mask"]
    fig, ax = new_page(6, assignment_titles[5], rows=2, cols=4, figsize=(11.69, 8.27))
    for axis, image, title in zip(ax, edge_images, edge_titles):
        show_image(axis, image, title, "gray")
    ax[-1].axis("off")
    finish_page(fig, 6, "Sobel, Prewitt, Laplacian and Canny edges; Laplacian and Gaussian unsharp sharpening.")

    # 7. Smoothing and blurring filters
    average_blur = cv2.blur(gray, (5, 5))
    gaussian_blur = cv2.GaussianBlur(gray, (5, 5), 0)
    median_blur = cv2.medianBlur(gray, 5)
    bilateral = cv2.bilateralFilter(gray, 9, 75, 75)
    blur_images = [gray, average_blur, gaussian_blur, median_blur, bilateral]
    blur_titles = ["Original", "Average Blur", "Gaussian Blur", "Median Blur", "Bilateral Filter"]
    fig, ax = new_page(7, assignment_titles[6], rows=2, cols=3)
    for axis, image, title in zip(ax, blur_images, blur_titles):
        show_image(axis, image, title, "gray")
    ax[-1].axis("off")
    finish_page(fig, 7, "Compare average, Gaussian, median and bilateral smoothing filters.")

    # 8. DCT and DFT
    dct_input = gray.astype(np.float32)
    pad_bottom = height % 2
    pad_right = width % 2
    if pad_bottom or pad_right:
        dct_input = cv2.copyMakeBorder(dct_input, 0, pad_bottom, 0, pad_right, cv2.BORDER_REFLECT)
    dct = cv2.dct(dct_input)
    dct_display = np.log1p(np.abs(dct))
    dft_shift = np.fft.fftshift(np.fft.fft2(gray))
    dft_magnitude = np.log1p(np.abs(dft_shift))
    fig, ax = new_page(8, assignment_titles[7], cols=3)
    show_image(ax[0], gray, "Original Grayscale", "gray")
    show_image(ax[1], dct_display, "DCT Magnitude (log)", "gray")
    show_image(ax[2], dft_magnitude, "Centered DFT Magnitude (log)", "gray")
    finish_page(fig, 8, "Display logarithmic magnitudes of the DCT and centered 2D DFT.")

    # 9. Frequency-domain low-pass filtering
    dft = np.fft.fft2(gray)
    dft_centered = np.fft.fftshift(dft)
    center_y, center_x = height // 2, width // 2
    half_h = min(30, max(1, height // 2))
    half_w = min(30, max(1, width // 2))
    low_pass_mask = np.zeros((height, width), dtype=np.float32)
    low_pass_mask[max(0, center_y-half_h):min(height, center_y+half_h),
                  max(0, center_x-half_w):min(width, center_x+half_w)] = 1.0
    filtered_frequency = dft_centered * low_pass_mask
    filtered_image = np.abs(np.fft.ifft2(np.fft.ifftshift(filtered_frequency)))
    frequency_spectrum = np.log1p(np.abs(dft_centered))
    fig, ax = new_page(9, assignment_titles[8], cols=3)
    show_image(ax[0], gray, "Original Grayscale", "gray")
    show_image(ax[1], frequency_spectrum, "Centered Frequency Spectrum", "gray")
    show_image(ax[2], filtered_image, "Low-Pass Filtered Result", "gray")
    finish_page(fig, 9, "Keep a centered 60x60 low-frequency region (smaller where image dimensions require it), then inverse transform.")

    # 10. RGB image and individual color channels
    red, green, blue = image_rgb[:, :, 0], image_rgb[:, :, 1], image_rgb[:, :, 2]
    fig, ax = new_page(10, assignment_titles[9], rows=2, cols=2)
    show_image(ax[0], image_rgb, "Original RGB Image")
    show_image(ax[1], red, "Red Channel", "Reds")
    show_image(ax[2], green, "Green Channel", "Greens")
    show_image(ax[3], blue, "Blue Channel", "Blues")
    finish_page(fig, 10, "Separate and display the red, green and blue intensity channels.")

    # 11. RGB to CMYK and HSI conversions
    rgb = image_rgb.astype(np.float32) / 255.0
    red_f, green_f, blue_f = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    black = 1.0 - np.max(rgb, axis=2)
    cmy_denominator = 1.0 - black
    cyan = np.divide(1.0 - red_f - black, cmy_denominator,
                     out=np.zeros_like(black), where=cmy_denominator > 1e-10)
    magenta = np.divide(1.0 - green_f - black, cmy_denominator,
                        out=np.zeros_like(black), where=cmy_denominator > 1e-10)
    yellow = np.divide(1.0 - blue_f - black, cmy_denominator,
                       out=np.zeros_like(black), where=cmy_denominator > 1e-10)
    rgb_sum = red_f + green_f + blue_f
    intensity = rgb_sum / 3.0
    minimum_rgb = np.minimum(np.minimum(red_f, green_f), blue_f)
    saturation = 1.0 - (3.0 * minimum_rgb / (rgb_sum + 1e-10))
    saturation[rgb_sum == 0] = 0
    numerator = 0.5 * ((red_f - green_f) + (red_f - blue_f))
    denominator = np.sqrt((red_f - green_f) ** 2 + (red_f - blue_f) * (green_f - blue_f))
    ratio = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 1e-10)
    theta = np.arccos(np.clip(ratio, -1.0, 1.0))
    hue = np.where(blue_f <= green_f, theta, 2.0 * np.pi - theta) / (2.0 * np.pi)
    hue = np.where(denominator > 1e-10, hue, 0.0)
    cmyk_hsi_images = [image_rgb, cyan, magenta, yellow, black, hue, saturation, intensity]
    cmyk_hsi_titles = ["Original RGB", "Cyan", "Magenta", "Yellow", "Black (K)", "Hue (H)", "Saturation (S)", "Intensity (I)"]
    cmyk_hsi_cmaps = [None, "cool", "spring", "Wistia", "gray", "hsv", "gray", "gray"]
    fig, ax = new_page(11, assignment_titles[10], rows=2, cols=4)
    for axis, image, title, cmap in zip(ax, cmyk_hsi_images, cmyk_hsi_titles, cmyk_hsi_cmaps):
        show_image(axis, image, title, cmap)
    finish_page(fig, 11, "Compute CMYK channels from normalized RGB and calculate HSI hue, saturation and intensity.")

    # 12. Watershed segmentation
    _, thresholded = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = np.ones((3, 3), dtype=np.uint8)
    opening = cv2.morphologyEx(thresholded, cv2.MORPH_OPEN, kernel, iterations=2)
    sure_background = cv2.dilate(opening, kernel, iterations=3)
    distance = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
    _, sure_foreground = cv2.threshold(distance, 0.45 * distance.max(), 255, 0)
    sure_foreground = np.uint8(sure_foreground)
    unknown = cv2.subtract(sure_background, sure_foreground)
    _, markers = cv2.connectedComponents(sure_foreground)
    markers = markers + 1
    markers[unknown == 255] = 0
    watershed_markers = cv2.watershed(image_bgr.copy(), markers.astype(np.int32))
    watershed_result = image_rgb.copy()
    watershed_result[watershed_markers == -1] = [255, 0, 0]
    fig, ax = new_page(12, assignment_titles[11], rows=2, cols=2)
    show_image(ax[0], image_rgb, "Original RGB Image")
    show_image(ax[1], thresholded, "Otsu Threshold", "gray")
    show_image(ax[2], distance, "Distance Transform", "magma")
    show_image(ax[3], watershed_result, "Watershed Boundaries (red)")
    finish_page(fig, 12, "Otsu thresholding, morphological opening, distance markers and the Watershed algorithm.")

print(f"\nPDF report created: {pdf_filename}")
