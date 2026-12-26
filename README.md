# Face Lab • Streamlit demo

The app runs locally on CPU with the included custom Siamese CNN weights and configuration. This folder supplements the training notebooks and testing scripts in the repository. It uses Streamlit directly, without FastAPI.

## Start on Windows
Use Python 3.11 or 3.12. Open CMD in this demo folder. On a fresh machine run:

    python -m venv .venv
    .venv\Scripts\activate
    python -m pip install -r requirements.txt
    python -m streamlit run app_v2.py --server.address localhost

On later runs activate the environment and run the last command. An existing working setup can use the last command directly. The OpenCV 4 wheel includes the Haar detector. Do not install a second OpenCV package in the same environment.

## Demo
1. Enrol a consenting volunteer. Enter a name, confirm permission, and capture webcam references or upload photos with one face each.
2. Check Gallery. Test a different photo in Image mode.
3. Try Video and Live webcam. Select a camera and processing interval. Stop the stream before changing modes.
4. Test an unenrolled volunteer with permission. Record misses and false accepts.

The detector crops faces. The model averages embeddings for the crop and its mirror, then normalizes the result. Nearest-reference matching uses squared Euclidean distance. The identification cutoff starts at 0.32. It differs from the verification threshold. Higher cutoffs can accept strangers. The validation threshold predates the revised camera preprocessing, so laptop accuracy needs separate testing. Boxes may lag between processed frames. This is a classroom demo.

Reference embeddings persist in .facelab_webcam_v2.json in the current user's home folder. Delete enrolled names in Gallery after use. Keep biometric files out of Git. Re-enrol after changing model weights.

## C4 plots
Run this from the demo directory with the original Colab verification results or a local copy:

    python c4.py "PATH_TO_RESULTS_FOLDER"

The folder must contain matching verification_results.npz, dataset_split.npz and the LFW cache (otherwise scikit-learn may download LFW). Outputs are pca_embeddings.png, distance_histogram.png and prediction_examples.png. Keep face examples private. These plots require the evaluation files and are not needed to run the app.
