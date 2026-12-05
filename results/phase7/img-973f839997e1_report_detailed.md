# NeuroLens detailed research report

**Report** img-973f839997e1 · **Image SHA-256** `973f839997e1723b8de874923999325b45e8c96cc031dbf78342fbf42262aa31` · **Generated** 2026-11-24T16:21:26+00:00

**Research use only. Not a clinical diagnosis and must not guide treatment.**

## Summary
This report presents the results of a research classification analysis performed by NeuroLens on an MRI slice image. The image was analyzed using multiple models, including a convolutional neural network (CNN), a vision transformer (ViT), and a U-Net segmentation model. The analysis was conducted on a 512 x 512 pixel image with three color channels. The results indicate that the highest-scoring class for both the CNN and ViT models is meningioma. The image passed all input validation and robustness checks, and no reference mask was used for evaluation. The results are intended for research purposes only and should not be used as a clinical diagnosis.

## Classification results
The CNN model assigned the highest probability to the class "meningioma" with a score of 91.27%. The ViT model also assigned the highest probability to "meningioma" with a score of 92.76%. The other classes included "notumor" (2.98% for CNN, 2.69% for ViT), "glioma" (2.96% for CNN, 2.40% for ViT), and "pituitary" (2.78% for CNN, 2.15% for ViT). These probabilities are the softmax outputs of the models and are not calibrated risk estimates.

## Model explanations
The Grad-CAM technique was used to visualize the model's attribution for the "meningioma" class. It highlights the regions of the image that contributed most to the model's prediction by weighting the final convolutional feature maps (conv_head) with the gradient of the predicted-class score. The resulting map is a model-attribution map and does not delineate or verify tumor tissue.

The U-Net segmentation overlay was produced using a model trained on BraTS 2021 FLAIR slices. The overlay is a research tool and should not be interpreted as a tumor boundary. The model's validation Dice score on held-out BraTS cases is 0.85, but the overlay's accuracy on other MRI sequences is not guaranteed. It is noted that the model marks tumor on 54% of no-tumor scans in the Nickparvar test JPEGs.

## Input screening
The image passed all input validation checks. The upload gate decision was SCREENING_PASSED. The input validation checks included decoding the image as 8-bit RGB, ensuring the minimum dimension of 128 pixels, checking grayscale contrast with a standard deviation of 45.6, verifying channel consistency with a maximum difference of 6 intensity levels, and confirming that the outer 8% border has a mean intensity of 13.6. The robustness checks included logit squeeze drift, confidence margin, noise margin collapse, and model agreement, all of which were passed.

## Models and processing
The CNN model used is efficientnet_b0, trained for 18 epochs with a best validation F1 score of 0.9906. The ViT model used is vit_base_patch16_224, trained for 14 epochs. The U-Net model used is resnet34, trained for 13 epochs. The preprocessing steps included decoding the image to 8-bit RGB, resizing to 224x224 for the classifier input, and applying ImageNet mean and standard deviation normalization. For segmentation, the image was converted to grayscale, scaled to the 1-99th percentile intensity range, and resized to 256x256.

## Limitations
This is research software output and not a clinical diagnosis. The class probabilities are the CNN's softmax outputs for one 2D slice and are not calibrated risk estimates. Grad-CAM shows model attribution, not tumor location or extent. The upload screen is reference-free: passing it does not prove the image is unmodified, and failing it does not prove an attack. The results are intended for research use only and must not guide treatment. The Dice/IoU against a reference mask was not computed because no reference mask was provided.

---

*Written by the local model `qwen3:8b` from the structured report; every number was checked against the measured values (20 s, attempt 1).*
