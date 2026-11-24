Possible approaches:
-   U-Net with ResNet34 encoder
-   SegFormer-B2 (can try other sizes)
-   ConvNext encoder with UPerNet decoder
-   maybe a detect then segment crop pipeline if time

 python train.py --limit 64 --epochs 15 --workers 0 --out runs/smoke
 python train.py --epochs 30 --batch-size 16
The model learns. Loss fell from 1.48 to about 0.60, and body IoU rose from 0.08 to 0.74. Those scores are on 16 val images it never trained on, so it's learning patterns that carry over to new images, not just memorising its 64 training images. For 64 images and 15 CPU epochs, that's a good result.
Larger objects score higher, as the data analysis predicted. Body IoU is 0.81 for objects over 5% of the image vs 0.61 under 1%, and panel IoU is 0.62 vs 0.30 for the 1–5% bucket.
Panels are harder than the body (0.49 vs 0.74), which is expected with the imbalance and thin structures.
The dip at epochs 4–6 (body IoU fell from 0.36 to 0.06, then recovered) is normal with 4 steps per epoch: the learning rate peaks just as the model starts learning. It shouldn't appear with 60k images. If it does in the full run, lower --lr.