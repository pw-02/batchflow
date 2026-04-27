## Datasets

### ImageNet-1K

#### 1. Download
Request access from [ImageNet](https://www.image-net.org/challenges/LSVRC/2012/2012-downloads.php#images). You must wait for approval before downloads are enabled.

Once approved:
1. Log in to your ImageNet account
2. Navigate to the [ILSVRC 2012](https://www.image-net.org/challenges/LSVRC/2012/2012-downloads.php#images) download page
3. Under **Images**, download:
   - `ILSVRC2012_img_train.tar` (Training images (Task 1 & 2))
   - `ILSVRC2012_img_val.tar` (Validation images (all tasks))

---

#### 2. Process & Upload
```bash
pip install boto3
aws configure

python imagenet_to_s3.py \
  --train_tar /path/to/ILSVRC2012_img_train.tar \
  --val_tar /path/to/ILSVRC2012_img_val.tar \
  --val_map imagenet_val_map.txt \
  --s3_bucket <bucket> \
  --s3_prefix imagenet-1k
```
---


### COCO (Retrieval / Karpathy Split)

#### 1. Download COCO data
Download and extract the [COCO](https://cocodataset.org/#download) 2014 images:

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
---

#### 2. Expected structure
```text
coco/
  train2014/
  val2014/
  dataset_coco.json
```
---

#### 3. Upload to S3
```bash
pip install boto3
aws configure

python upload_folder_to_s3.py \
  --local_dir ./coco \
  --s3_bucket <bucket> \
  --s3_prefix coco
```
