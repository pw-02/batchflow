# Prepare Datasets

## ImageNet-1K

### 1. Download

To access the dataset, first request permission from the official ImageNet website:  
https://www.image-net.org/challenges/LSVRC/2012/2012-downloads.php#images  

> **Note:** Downloads are only enabled after your request is approved.

Once approved:

1. Log in to your ImageNet account  
2. Navigate to the ILSVRC 2012 download page  
3. Under **Images**, download the following files:
   - `ILSVRC2012_img_train.tar` — training images  
   - `ILSVRC2012_img_val.tar` — validation images  

```bash
# Download ImageNet images
wget https://www.image-net.org/data/ILSVRC/2012/ILSVRC2012_img_train.tar
wget https://www.image-net.org/data/ILSVRC/2012/ILSVRC2012_img_val.tar

# Download validation labels
wget https://raw.githubusercontent.com/tensorflow/models/master/research/slim/datasets/imagenet_2012_validation_synset_labels.txt
```

---

### 2. Process & Upload

Install dependencies and configure AWS:

```bash
pip install boto3
aws configure
```

Run the preprocessing and upload script:

```bash
python imagenet_to_s3.py \
  --train_tar /path/to/ILSVRC2012_img_train.tar \
  --val_tar /path/to/ILSVRC2012_img_val.tar \
  --val_map /path/to/imagenet_2012_validation_synset_labels.txt \
  --s3_bucket <your-bucket-name> \
  --s3_prefix imagenet-1k
```

---

## Open Images

We follow the official instructions from the Open Images repository:  
https://github.com/cvdfoundation/open-images-dataset  

Instead of downloading locally and re-uploading, we **sync directly from the public S3 bucket into our own S3 bucket** to avoid unnecessary data transfer.

> ⚠️ Do **not** use `--no-sign-request` when copying into your own bucket. You must be authenticated to write to your bucket.

> 💡 To evaluate data loading performance, we use the **validation split only**. The full training set is only required for training convergence experiments.

### Sync to your S3 bucket

```bash
aws s3 sync s3://open-images-dataset/validation s3://<your-bucket>/open-images/validation
```

---
## COCO (Retrieval / Karpathy Split)

### 1. Download COCO data

Download and extract the COCO 2014 images:

```bash
# Images
wget http://images.cocodataset.org/zips/train2014.zip
wget http://images.cocodataset.org/zips/val2014.zip

unzip train2014.zip
unzip val2014.zip
```

Download the Karpathy split annotations used for retrieval tasks:

```bash
# Karpathy split annotations (ALBEF)
wget https://storage.googleapis.com/sfr-pcl-data-research/ALBEF/data.tar.gz
tar -xvzf data.tar.gz
```
Expected structure:

```text
coco/
  train2014/
  val2014/
  data/
```

---

### 3. Upload to S3

```bash
python upload_folder_to_s3.py \
  --local_dir ./coco \
  --s3_bucket <bucket> \
  --s3_prefix coco
```