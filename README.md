# Image processing and isolated character recognition

**Mustak Ahamed Sk** · **BWU/BCA/23/762**

[Open the notebook](Mustak_Ahamed_Sk_Image_Processing.ipynb) · [12 lab exercises](Mustak_Ahamed_Sk_BWU_BCA_23_762_Image_Processing_Lab_Results.pdf) · [Recognition report](Mustak_Ahamed_Sk_Recognition_Report.pdf)

![Examples of correct and incorrect predictions](predictions.png)

| Test | Correct | Accuracy |
| --- | ---: | ---: |
| Handwritten digits from scikit-learn | 350 / 360 | 97.22% |
| Generated uppercase letters in an unseen font | 242 / 416 | 58.17% |

The models expect one isolated symbol per image. The letter result measures a change in typeface. Handwritten letters, connected words and full pages have not been evaluated.

## Google Colab

[Open in Colab](https://colab.research.google.com/github/Soul5Hyper/image-processing-lab/blob/main/Mustak_Ahamed_Sk_Image_Processing.ipynb). Run **Setup** once and then run any assignment. Each assignment prints the student name and code, prompts for a JPG, PNG or TIFF, and displays lettered panels. For watershed segmentation go straight to Assignment 12.

Set `MODE = "reuse"` in Setup to upload once or `MODE = "sample"` to reproduce the saved flower examples. Run all 12 exercises before exporting the PDF. Continue through the recognition and report cells to download the results ZIP.

## Local run with Python 3.12

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python lab.py
python recognition.py
python report.py
```

The scripts overwrite the matching output files in the working directory. The report uses the measured results and checks the error counts before rendering. Update the discussion if the experiment changes.

For custom inputs, run `python lab.py photo.jpg` or `python recognition.py digits digit.png`. Replace `digits` with `letters` for uppercase letters. Use a close crop with a plain border. The recognition script retrains both models each time. See [metrics.json](metrics.json) for per-class results and confusion matrices.

## Sources

The lab adapts the supplied Colab exercises by Shombhunath Karan. The project paper follows the supplied PDF format. The recognition experiment uses scikit-learn's digits dataset, OpenCV Hershey fonts and support vector classifiers. See the report for references. The flower photograph is scikit-learn's sample flower.jpg [from Flickr](https://www.flickr.com/photos/vultilion/6056698931/), credited in the dataset README to danielbuechele under [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/). The lab shows the original and processed variants.
