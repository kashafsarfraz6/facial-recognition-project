# Face Lab | Facial recognition with a Siamese CNN

**Kashaf Sarfraz · 240901016 · BS Artificial Intelligence · IST Islamabad**  
Artificial Neural Networks and Deep Learning | Semester project

Face Lab compares faces using a custom PyTorch network trained from scratch on Labeled Faces in the Wild (LFW). The local Streamlit app lets a user enrol consenting volunteers and test recognition on photos, video files and a laptop webcam. The trained checkpoint is included, so the demo does not require Colab or a dataset download.

## Run the demo on Windows

Download and extract the repository, or clone it and open Command Prompt in the folder containing `app_v2.py`. Use Python 3.11 or 3.12 and a fresh environment.

```bat
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python -m streamlit run app_v2.py --server.address localhost
```

Open http://localhost:8501 if the browser does not open automatically. Keep the terminal open. On later runs, activate the environment and run the last command. The app loads the model on CPU and caches it. It uses Streamlit directly and does not include a FastAPI service.

### Demo walkthrough

1. In **Enrol**, enter a name and confirm permission. Capture ten webcam references while changing the face angle slightly, or upload photos with one clear face each.
2. Check **Gallery** for the reference count. Use a different photo in **Image** to test the match.
3. In **Video** or **Live webcam**, select a recognition interval of 2–4 frames. Check boxes, predicted names, squared distances, processing latency and FPS. The app holds the previous boxes between processed frames, so fast motion can cause lag.
4. Try a consenting person who is absent from the gallery. Record false matches as well as correct rejections. Stop the stream before changing modes.
5. Remove the volunteers in **Gallery** when finished. The app stores embeddings locally in `.facelab_webcam_v2.json` under the current user's home directory. Re-enrol after changing weights or preprocessing.

If the camera is unavailable, close other camera applications, allow camera access and try another camera index. If CascadeClassifier is missing, use the fresh environment above with the specified OpenCV 4 wheel. Avoid installing multiple OpenCV distributions into one environment.

## Repository guide

| Path | Purpose |
| --- | --- |
| notebooks/01_Data_Exploration.ipynb | LFW plots, split, triplets, mining, CNN training and checkpoint comparison |
| notebooks/02_Model_Testing.ipynb | Colab testing workflow and earlier centroid experiment |
| model.py, test.py | Network definition and independent checkpoint loader |
| test_verification.py | Pair generation, validation cutoff, verification metrics and ROC |
| test_identification.py | Nearest-reference evaluation on known and unregistered identities |
| c4.py | PCA, distance histograms and example predictions |
| app_v2.py, recognition.py | Streamlit interface, preprocessing and gallery matching |
| final_model.pth, model_config.json | Selected weights, model settings and separate decision thresholds |
| requirements.txt | Local demo and plotting dependencies |

## Data and training

LFW contains 13,233 images of 5,749 identities. For triplet generation, 1,680 identities with at least two images were retained. The split uses seed 42 and assigns identities before assigning their photos. The notebook checks that no identity occurs in two splits.

| Split | Identities | Images |
| --- | ---: | ---: |
| Train | 1,176 | 6,617 |
| Validation | 252 | 1,186 |
| Test | 252 | 1,361 |

The custom dataset draws two distinct photos of the same person and a negative from a different identity. A shared CNN uses four convolutional blocks with 16, 32, 64 and 128 channels, ReLU, max pooling, adaptive pooling and a fully connected layer. A 128-value vector keeps gallery comparisons compact. L2 normalization gives each embedding unit length.

For squared Euclidean distance, the manual loss is `max(0, d(anchor, positive) - d(anchor, negative) + 0.2)`. The margin is a starting separation target on the normalized distance scale of 0 to 4. It was not established as optimal.

- **Easy** negatives already satisfy the margin. The initial run selected no eligible triplets, so its mean training loss was undefined.
- **Semi-hard** negatives are farther than the positive but inside the margin. This strategy gave the strongest initial validation AUC and was used for further training.
- **Hard** negatives are at least as close as the positive. Loss stayed near 0.2 in the initial experiment.

After 20 epochs in the semi-hard run, a five-epoch fine-tuning experiment used inverse-frequency anchor sampling, horizontal flips and brightness/contrast changes on training images. Optimization epoch 4 gave the highest validation identification score among those five epochs.

### Reproduce training in Colab

Use a GPU runtime with PyTorch, torchvision, NumPy, pandas, scikit-learn, Matplotlib and seaborn. Mount Google Drive and set the notebook project path to a separate experiment folder. Keep the submitted weights and configuration backed up.

1. Run A1 and A2 in the training notebook. On a first run, skip the block labelled “Load previously saved dataset split” before `np.savez`. Save the newly calculated indices and copy the split to Drive. On later runs, load that saved split.
2. Run A3, A4 and B1–B3 to create loaders, test mining, train the three models and plot the comparison. Run the semi-hard continuation and save the checkpoint and settings.
3. Before the verification calls, put the repository's model.py, test.py and test_verification.py in the Drive project folder. Back up existing results before any checkpoint replacement. Backup cells that expect previous verification outputs require an earlier verification run.
4. For the optional balanced experiment, run cells 55–69. Check the comparison before promoting any candidate. Cells 70–73 reflect the submitted run and include fixed settings. For a new run, use its own validation metrics, threshold and best epoch. Training results may vary.

## Independent evaluation

Use a separate working copy. Place the Python scripts, weights, configuration and the original `dataset_split.npz` together. The split comes from A2. The scripts use the cached LFW dataset or fetch it when missing. Install torchvision compatible with your PyTorch version for verification. From the working directory run:

```bat
python -m pip install torchvision
python test.py
python test_verification.py
python test_identification.py
python c4.py .
```

Verification writes the validation-selected pair threshold to the working copy of model_config.json and creates roc_curve.png and verification_results.npz. Identification reads the cached embeddings and writes identification_metrics.json. Use the same checkpoint, split and configuration throughout. The earlier centroid notebook can overwrite the identification cutoff, so keep it separate from the final nearest-reference configuration.

C4 generates pca_embeddings.png, distance_histogram.png and prediction_examples.png. PCA shows two projected dimensions for eight identities. Overlap in the distance distributions helps explain false matches and rejections. Keep face examples and raw embeddings private.

## Recorded results

| Selected checkpoint | Result | Evaluation |
| --- | ---: | --- |
| Verification ROC AUC | 0.9153 | Validation |
| Verification accuracy | 81.52% | Test pairs, training notebook cell 72 |
| Verification ROC AUC | 0.9022 | Test pairs, cell 72 |
| Verification threshold | 1.3714 | Validation pair calibration |
| Identification balanced score | 57.91% | Validation, cell 69 |
| Known-person Top-1 before rejection | 48.78% | Validation, cell 69 |
| Identification threshold | 0.32 | Validation gallery calibration |

Verification asks whether two photos belong to the same person. Identification searches the gallery for the nearest reference and returns Unknown above the cutoff. The validation gallery enrolled 176 of 252 identities, using up to ten references each and separate queries. The balanced score averages correct identification of enrolled queries and correct rejection of unregistered queries.

The final verification score is a follow-up evaluation on a previously examined test split. Earlier checkpoint scores do not describe the final weights. The identification figures above are validation results. Run the separate identification script for final test metrics.

## Limitations

The app uses OpenCV for frontal face detection and averages embeddings of original and mirrored crops. Webcam crops, lighting and pose can differ from LFW. The identification cutoff was selected on LFW and has not been independently calibrated for the revised webcam pipeline. Raising it can increase false matches. This is a classroom demonstration with limited identification accuracy. Do not use it for access control or consequential decisions.
