# Dataset Card — NIH ChestX-ray14

## Selection
The first project dataset is NIH ChestX-ray14, provided by the US National Institutes of Health Clinical Center.

- Official download: https://nihcc.app.box.com/v/ChestXray-NIHCC
- Dataset description and citation: Wang et al., *ChestX-ray8: Hospital-scale Chest X-ray Database and Benchmarks on Weakly-Supervised Classification and Localization of Common Thorax Diseases*, CVPR 2017.
- Official dataset size: 112,120 frontal-view chest X-ray images from 30,805 patients.
- Labels: 14 radiographic finding labels extracted automatically from reports, plus the special metadata label `No Finding`.
- Use terms: NIH states that use of the images is unrestricted, subject to attribution. Include the official download link, acknowledge the NIH Clinical Center, and cite the CVPR 2017 paper.

## Intended use
Educational and research development of a multi-label image-classification pipeline. It is not for clinical use, diagnosis, triage, or treatment decisions.

## Important limitations
- Labels are automatically extracted from reports and are not equivalent to independent expert annotations for every image.
- Multiple findings can be present in one image; this is a multi-label task.
- The dataset can contain class imbalance, label noise, and institutional/population bias.
- Images from the same patient must not be distributed across train, validation, and test partitions.
- Strong performance on this dataset does not establish generalization or clinical safety.

## Required citation
Wang, X. et al. (2017). *ChestX-ray8: Hospital-scale Chest X-ray Database and Benchmarks on Weakly-Supervised Classification and Localization of Common Thorax Diseases*. IEEE Conference on Computer Vision and Pattern Recognition (CVPR), pp. 3462–3471.

## Local directory expectation
Download the dataset yourself from the official NIH source and extract it locally. Do not upload the image archive to GitHub.

Expected layout:
```text
ml/data/
└── raw/
    ├── Data_Entry_2017.csv
    └── images/
        ├── images_001/
        ├── images_002/
        └── ...
```

The preprocessing script records image filenames rather than machine-specific absolute paths. The image directory can contain nested folders.
