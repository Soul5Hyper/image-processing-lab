"""Generate the four-page report for the supplied experiment."""
import json
from io import BytesIO
import cv2
import numpy as np
from PIL import Image
from sklearn.datasets import load_sample_image, load_digits
from reportlab.lib.utils import ImageReader
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph
from reportlab.pdfgen.canvas import Canvas
from recognition import AUTHOR, CODE, normalize

data = json.load(open('metrics.json'))
digits, letters = data['digits'], data['letters']
assert (digits['errors'], letters['errors']) == (10, 174), "Update the analysis for this run"
c = Canvas('Mustak_Ahamed_Sk_Recognition_Report.pdf', pagesize=(595,842))
title = 'Handwritten Digit and Character Recognition System'
c.setAuthor(AUTHOR)
c.setTitle(title)
ink, teal = '#162f47', '#006e68'
def text(x,y,s,size=10,font='Helvetica',color=ink,center=False):
    c.setFillColor(color)
    c.setFont(font,size)
    (c.drawCentredString if center else c.drawString)(x,842-y,s)
def rule(y):
    c.setStrokeColor('#afc5cf')
    c.line(40,842-y,555,842-y)
def page(i,label):
    text(40,35,'IMAGE PROCESSING LAB     /     '+label,9,'Helvetica-Bold',teal)
    text(535,35,'%02d'%i,10,'Helvetica-Bold')
    rule(46)
    rule(797)
    text(40,816,AUTHOR+'     /     '+CODE,9)
    text(400,816,'Soul5Hyper/image-processing-lab',9)
def col(x,y,items,w=247):
    for item in items:
        h=item.startswith('#')
        style=ParagraphStyle('p',fontName='Times-Bold' if h else 'Times-Roman',
            fontSize=12.5 if h else 11,leading=15 if h else 14.3,
            textColor=teal if h else ink,alignment=0 if h else 4)
        p=Paragraph(item.lstrip('#'),style)
        height=p.wrap(w,900)[1]
        p.drawOn(c,x,842-y-height)
        y+=height+9
    print('Column end',round(y))
def pic(a,x,y,w,h):
    c.drawImage(ImageReader(Image.fromarray(a)),x,842-y-h,w,h)
page(1,'PROJECT REPORT')
text(297,88,title,21,'Times-Bold',ink,True)
text(297,116,AUTHOR,14,'Times-Bold',teal,True)
text(297,135,CODE,10,'Helvetica',ink,True)
rule(154)
col(40,173,[
'<b>Abstract.</b> A handwritten 9 can look like an 8 when its tail bends back toward the loop. A similar problem arises when the same letter appears in two different scripts. This project measures both sources of error with two small classifiers. One reads handwritten digits. The other reads uppercase letters rendered in several fonts.',
'Both classifiers use the same image preparation steps. Each symbol is cropped, centered and resized before classification. The digit classifier correctly labeled 350 of 360 test images. The letter classifier correctly labeled 242 of 416 images in a font excluded from training.',
'<b>Keywords</b>   Image processing, digit recognition, support vector machines, OpenCV, font variation.',
'#I. Introduction',
'Consider a form with a separate box for each character of a student code. A numeric box might hold a 0, while a letter box might hold an O. Knowing the expected type of each box reduces the number of labels the classifier must consider.',
'The program accepts a single cropped symbol and a choice of digit or letter. This matches the part of a form-reading system that operates after the boxes have been located. The user supplies the crop and the expected type.',
'The companion lab explores twelve operations on a color photograph. Its results help explain how filters change edges, how thresholding separates regions and how a representation can discard useful detail.'])
col(308,173,[
'#II. Background',
'<b>Image representation.</b> A grayscale image records one intensity per pixel. The handwritten digits in the scikit-learn digits dataset [1] occupy only eight rows and eight columns. A one-pixel change can therefore alter the apparent shape of a loop or the length of a stroke.',
'<b>Thresholding.</b> A fixed threshold assigns every pixel above a chosen value to one group. Otsu’s method [2] instead selects a threshold from the intensity histogram. Here the thresholded image locates the symbol. The classifier still receives the gray levels inside its bounding box.',
'<b>Classification.</b> A support vector classifier [3] learns boundaries between labels. A radial basis function gives similar feature vectors a larger similarity score. The input therefore needs consistent placement and scale. Otherwise two nearly identical symbols could occupy different parts of the feature vector.',
'#III. Questions for the experiment',
'<b>1.</b> How often does the classifier recover the correct label for a handwritten digit held out from training?',
'<b>2.</b> How well does the same procedure recognize uppercase letters when the test font changes?',
'<b>3.</b> Which pairs of labels account for repeated mistakes, and where should a reviewer concentrate attention?',
'The two tests use different sources and different splits. Their scores answer separate questions. A direct comparison cannot isolate the effect of handwriting alone.'])
c.showPage()
page(2,'METHOD')
text(40,83,'From image pixels to a single label',21,'Times-Bold')
img=load_sample_image('flower.jpg')
g=cv2.cvtColor(img,cv2.COLOR_RGB2GRAY)
for i,(a,name) in enumerate(zip([img,g,cv2.equalizeHist(g),cv2.Canny(g,100,200)],['RGB input','Grayscale','Equalized','Canny edges'])):
    pic(a,40+i*130,106,124,83)
    text(40+i*130,204,name,9,'Helvetica-Bold')
text(40,225,'Fig. 1.  The flower photograph from the lab shows how preprocessing changes the same image.',10,'Times-Italic')
rule(242)
col(40,260,[
'#IV. Image processing lab',
'<b>Intensity and contrast.</b> The first four exercises convert the input to grayscale, increase brightness and contrast, compare a binary mask with its inverse, and plot histograms before and after equalization. The dark leaves become more distinct after equalization in Fig. 1.',
'<b>Neighborhood operations.</b> Exercises 5 to 7 compare mean and median filters, derivative operators, sharpening and smoothing. The edge map preserves petal boundaries but removes most of the intensity information inside each petal.',
'<b>Frequency and color.</b> Exercises 8 and 9 visualize the discrete cosine and Fourier transforms, then reconstruct an image using low frequencies. Exercises 10 and 11 separate RGB channels and compute CMYK and HSI components.',
'<b>Segmentation.</b> Exercise 12 uses a distance transform to seed watershed regions. The resulting boundaries depend on the seed locations. A dark foreground may require reversing the threshold polarity.',
'#V. Recognition inputs',
'The digit dataset contains 1,797 labeled examples. Multiplying each original intensity by 255/16 maps its range to the same approximate scale as the rendered letters. The photograph in Fig. 1 is only a lab input. Neither classifier trains on the flower.'])
col(308,260,[
'#A. Locating the symbol',
'The program computes an Otsu mask for each crop. If most border pixels are bright, it reverses the mask and grayscale values so the foreground is bright on a dark background. A blank mask triggers an error.',
'The smallest rectangle around the foreground defines the crop. The longer dimension sets the side of a square canvas. Centering the cropped intensities on that canvas preserves the aspect ratio of narrow symbols such as 1.',
'#B. Feature construction',
'The square is resized to 16 by 16 pixels with area interpolation. A two-pixel border on every side produces a 20 by 20 image. Reading the pixels row by row yields 400 values, each divided by 255.',
'Resizing standardizes the input shape. It cannot restore detail lost in an eight-pixel source. An isolated noise pixel outside a symbol can also enlarge the bounding rectangle and shrink the useful part of the image.',
'#C. Learning the labels',
'Two support vector classifiers use an RBF kernel, a penalty parameter C of 10 and the default scale rule for gamma. The numeric model chooses among ten labels. The alphabetic model chooses among 26 uppercase labels.',
'For a custom image, the command-line program trains both models, loads the crop in grayscale and prints the predicted label alongside the student details.'])
c.showPage()
page(3,'EVALUATION')
text(40,83,'Test design and measured results',21,'Times-Bold')
col(40,104,['#VI. Handwritten digits',
'The split preserves the approximate frequency of each digit. A fixed random seed of 762 assigns 1,437 images to training and 360 to testing. The split operates on images. It does not guarantee a different set of writers in each partition.'])
col(308,104,['#VII. Synthetic uppercase letters',
'OpenCV renders 80 examples per letter with varying rotation, shear and stroke width. Four fonts supply 64 examples per class for training. All 16 Script Simplex examples per class are reserved for testing.'])
for i,row in enumerate([['Evaluation measure','Digits','Letters'],['Training images','1,437','1,664'],['Test images','360','416'],['Correct predictions','350','242']]+[[label]+[f'{100*(d[key] if key=="accuracy" else d[key]["f1-score"]):.2f}%' for d in [digits,letters]] for label,key in [('Accuracy','accuracy'),('Macro F1','macro avg'),('Weighted F1','weighted avg')]]):
    y=246+i*23
    c.setFillColor(ink if not i else ('#e8f2f3' if i%2 else '#f6f9fa'))
    c.rect(40,842-y-6,515,23,fill=1,stroke=0)
    for x,s in zip([52,305,443],row):
        text(x,y,s,10,'Helvetica-Bold' if i in [0,4] else 'Helvetica','white' if not i else ink)
text(40,411,'Table 1.  Scores on held-out examples. Macro F1 weights each class equally. Weighted F1 uses class counts.',10,'Times-Italic')
c.drawImage('predictions.png',40,842-637,515,206)
text(40,655,'Fig. 2.  Selected successes and errors from each test set. Red labels mark incorrect predictions.',10,'Times-Italic')
col(40,680,['#Reading the results','The digit model made 10 errors. Five of them were predictions of 9. The varied true labels show that more than one stroke pattern can lead to the same incorrect answer.'])
col(308,680,['#The effect of a new script','The letter model made 174 errors. Every class had 16 test examples, so macro and weighted F1 are equal. The aggregate score hides sharp differences between individual letters.'])
c.showPage()
page(4,'DISCUSSION')
text(40,83,'Which symbols need review?',21,'Times-Bold')
for i,(a,b) in enumerate([('J','I'),('O','G'),('I','J'),('M','W'),('Y','V')]):
    n=letters['matrix'][ord(a)-65][ord(b)-65]
    y=119+i*23
    text(40,y,a+' read as '+b,10,'Helvetica-Bold')
    for width,color in [(368,'#e5eef1'),(23*n,teal)]:
        c.setFillColor(color)
        c.rect(125,842-y-1,width,10,fill=1,stroke=0)
    text(508,y,f'{n} / 16',10)
text(40,237,'Fig. 3.  Selected letter confusions. Each bar counts one wrong prediction among 16 images of the true letter.',10,'Times-Italic')
rule(252)
col(40,270,[
'#VIII. Error analysis',
'The model labeled every Script Simplex J as I. The reverse mistake occurred in 14 of 16 cases. Together these two directions account for 30 of the 174 letter errors. A reviewer who sees either prediction should inspect the lower stroke of the original crop.',
'The pattern differs for digits. No single ordered pair repeated. The three errors on true 9s produced three different labels, 3, 5 and 8. Checking only one pair would therefore miss most of the observed digit errors.',
'#Limitations',
'The letter test measures a change of rendered typeface. Actual handwriting varies with the writer, writing surface, pen and spacing. The synthetic images cannot establish an accuracy figure for handwritten names.',
'The recognition program expects one isolated symbol. It has no page detector, line segmenter or language model. A connected word, multiple digits in a single crop or a dark border can produce misleading results.',
'#Next experiment',
'Collect examples from multiple writers, reserve entire writers for the final test and keep a separate validation set for tuning. Compare the present pixel features with gradient features on exactly the same crops. Report results separately for clean and noisy inputs.'])
col(308,270,[
'#IX. Conclusion',
'The digit classifier identified 350 of 360 handwritten examples. The uppercase classifier identified 242 of 416 generated letters in an unseen font. The errors on I and J show why the letter model needs more varied training data before it can support automatic form entry.',
'#Reproducing the experiment',
'Run the notebook from the first cell or execute lab.py and recognition.py with the listed Python dependencies. The lab writes a cover and twelve result pages. The recognition script writes predictions.png and metrics.json.',
'The JSON file contains the label order, confusion matrices and class scores. Rows correspond to the true labels and columns to the predictions. The project README links the notebook and reports.',
'#References and materials',
'[1] E. Alpaydin and C. Kaynak. Optical Recognition of Handwritten Digits. UCI Machine Learning Repository, 1998. Digit images distributed with scikit-learn.',
'[2] N. Otsu. A Threshold Selection Method from Gray-Level Histograms. IEEE Transactions on Systems, Man, and Cybernetics, 9(1), 62-66, 1979.',
'[3] C. Cortes and V. Vapnik. Support-vector networks. Machine Learning, 20, 273-297, 1995.',
'The twelve exercises adapt the supplied lab notebook by Shombhunath Karan. The project report follows the supplied paper’s two-column format.'])
c.save()
