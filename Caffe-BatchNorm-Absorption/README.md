# 🛠️ Caffe BatchNorm Absorption

This repository provides a Python script to absorb BatchNorm layers into convolution layers in **Caffe** models, optimizing inference speed.

## ⚙️ Features
- Supports convolution + BatchNorm pairs
- Automatically updates weights
- Does not support deconv or fully connected layers

## 📚 Usage

```bash
python absorb_batchnorm.py --prototxt_in model_bn.prototxt \
                           --prototxt_out model_no_bn.prototxt \
                           --caffemodel_in model_bn.caffemodel \
                           --caffemodel_out model_no_bn.caffemodel
```

## 🔧 Requirements

- Python 2.7/3.x
- Caffe
- NumPy
