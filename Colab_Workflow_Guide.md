# Google Colab workflow

1. Open https://colab.research.google.com/
2. Select New Notebook.
3. Runtime > Change runtime type > T4 GPU (if available).
4. In the first cell:
```python
!git clone YOUR_REPOSITORY_URL
%cd Brain-Tumor-Classification
!pip install -r requirements.txt
```
5. Download data:
```python
!python download_dataset.py
```
6. Prepare splits:
```python
!python src/prepare_data.py
```
7. Train models one by one:
```python
!python src/train.py --model ann --epochs 20
!python src/train.py --model cnn --epochs 20
!python src/train.py --model mobilenetv2 --epochs 20
```
8. Evaluate each:
```python
!python src/evaluate.py --model ann
!python src/evaluate.py --model cnn
!python src/evaluate.py --model mobilenetv2
```
9. Download or commit the resulting plots, metrics, and model files. Check model file size before committing.
10. For an unseen image, upload a permitted test image and run `src/predict.py`.

Do not run every command blindly: inspect the dataset output and resolve errors first. Keep the test set separate from model selection.
