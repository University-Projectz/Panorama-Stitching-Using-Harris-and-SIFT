# Panorama Stitching Using Harris and SIFT

This project joins overlapping photos into one wide panorama using classical computer vision, with no training and no deep learning.

It is an educational project for the **Computer Vision** course. We built it to sharpen our skills in panorama stitching by writing and explaining each stage of the pipeline, from the raw photos to the final image.

![Panorama of Newell-Simon Hall, made from six photos](Outputs/Panoramas/NSH_Row1_Cropped.jpg)

The project has two parts:

- **Five notebooks** that explain the pipeline step by step and stitch three scenes of up to 12 photos.
- **A web app** that stitches any two overlapping photos you upload.

## How It Works

| Step | Method | Purpose |
|---|---|---|
| 1. Preprocessing | Resizing, cylindrical projection | Prepare the photos and reduce distortion in wide scenes |
| 2. Feature detection | Harris corners | Find distinctive points in each photo |
| 3. Feature description | SIFT descriptors | Describe each point with 128 numbers |
| 4. Matching | Lowe's ratio test | Find the same points in neighbouring photos |
| 5. Alignment | RANSAC | Compute the transform between photos and ignore matches that do not fit |
| 6. Blending | Warping, average blending | Place the photos on one canvas and average the overlap |
| 7. Cropping | Largest valid rectangle | Remove the black borders |

## Results

| Scene | Photos | Matches that fit the alignment |
|---|---|---|
| Flower | 4 | 80% |
| Zijing | 12 | 83% |
| NSH | 6 | 92% |

**Flower**

![Flower panorama](Outputs/Panoramas/Flower_Cropped.jpg)

**Zijing**

![Zijing panorama](Outputs/Panoramas/Zijing_Cropped.jpg)

**Known limitations:** average blending leaves visible edges where the brightness differs, and moving objects look transparent. Notebook 05 compares it with seam-cut blending and the OpenCV stitcher.

## Installation

You need [Python](https://www.python.org/downloads/) 3.10 or newer and [Git](https://git-scm.com/downloads).

1. Download the project:

   ```
   git clone https://github.com/University-Projectz/Panorama-Stitching-Using-Harris-and-SIFT.git
   cd Panorama-Stitching-Using-Harris-and-SIFT
   ```

   Without Git, choose **Code → Download ZIP** on the GitHub page and extract the file.

2. Install the required packages:

   ```
   pip install -r requirements.txt
   ```

## Usage

### Web App

```
streamlit run app.py
```

1. Upload two overlapping photos, or choose a sample pair (**Flower**, **Zijing** or **NSH**).
2. Click **Create panorama**.
3. Download the result, or open **How it was made** to see the corners and matches.

For the best result, stand in one place, turn the camera slightly between the photos, and keep at least a third of the scene in both.

### Notebooks

```
jupyter notebook
```

Open the `Notebooks` folder and run the notebooks in order, because each one uses the output of the previous ones.

| Notebook | Content |
|---|---|
| [01_Preprocessing](Notebooks/01_Preprocessing.ipynb) | Dataset description, resizing, cylindrical projection |
| [02_Feature_Detection](Notebooks/02_Feature_Detection.ipynb) | Harris corners, SIFT descriptors |
| [03_Matching_Homography](Notebooks/03_Matching_Homography.ipynb) | Feature matching, RANSAC, scene alignment |
| [04_Warping_Blending](Notebooks/04_Warping_Blending.ipynb) | Warping, average blending, cropping |
| [05_Results_Evaluation](Notebooks/05_Results_Evaluation.ipynb) | Evaluation, comparison with other methods, references |

## Project Structure

```
├── Dataset/
│   ├── Raw/             Original photos
│   └── Preprocessed/    Output of notebook 01
├── Notebooks/           The pipeline, step by step
├── Outputs/
│   ├── Features/        Output of notebook 02
│   ├── Transforms/      Output of notebook 03
│   └── Panoramas/       Output of notebook 04
├── src/                 Code used by the web app
├── app.py               Web app (Streamlit)
└── requirements.txt     Required packages
```

## Dataset

The photos come from the example data of [OpenPano](https://github.com/ppwwyyxx/OpenPano) by Yuxin Wu ([download page](https://github.com/ppwwyyxx/OpenPano/releases/tag/0.1)).

| Scene | Photos | Content |
|---|---|---|
| Flower | 4 | Close view of a blossoming branch |
| Zijing | 12 | Zijing Apartment, Tsinghua University, China |
| NSH | 36 (first 6 used) | Newell-Simon Hall, Carnegie Mellon University, USA |

Flower and Zijing photos © Jia Kai, distributed with the OpenPano example data.

## Authors

- **Mina Wagih** – [@MinaWagihz](https://github.com/MinaWagihz)
- **Laila Osama** – [@leleosabry-max](https://github.com/leleosabry-max)

## Supervisor

- **Eng. Mina Naser** – [@Naser215](https://github.com/Naser215)
