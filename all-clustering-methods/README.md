# Student Engagement Clustering: Eight Methods Compared

This project applies the clustering families in the lecture to one shared set of **240 synthetic student records**. It uses the assignment’s three engagement measures: attendance rate, assignment submission rate, and learning-platform sessions per week. Assessment average is in the source CSV but is intentionally excluded because the assignment marks it optional and this analysis focuses on participation.

> **Important:** the records are simulated for learning. The profiles and scores are not findings about real students.

## Algorithms included

| Family | Methods in this project | How the family forms groups |
|---|---|---|
| Centroid-based | K-Means, K-Medoids | Groups points around a mean center or representative observation |
| Hierarchical | Agglomerative, Divisive / Bisecting K-Means | Builds groups by merging or splitting them |
| Density-based | DBSCAN, HDBSCAN | Finds dense regions and may mark sparse points as noise |
| Model-based | Gaussian Mixture Model | Estimates probability distributions for group membership |
| Graph-based | Spectral Clustering | Uses a similarity graph and partitions its structure |

All algorithms receive the same standardized three-feature matrix. K is set to 3 for methods that require it. DBSCAN searches a small documented parameter grid and limits its selection to settings that mark no more than 20% of records as noise. HDBSCAN uses `min_cluster_size=10` and `min_samples=5`.

## Results from the supplied synthetic data

| Method | Groups (noise excluded) | Noise records | Silhouette* |
|---|---:|---:|---:|
| K-Means | 3 | 0 | 0.598 |
| K-Medoids | 3 | 0 | 0.598 |
| Agglomerative | 3 | 0 | 0.593 |
| Divisive / Bisecting K-Means | 3 | 0 | 0.597 |
| DBSCAN | 3 | 48 | 0.681 |
| HDBSCAN | 2 | 1 | 0.549 |
| Gaussian Mixture Model | 3 | 0 | 0.598 |
| Spectral Clustering | 3 | 0 | 0.598 |

\*For density methods, the silhouette score is calculated only on records assigned to clusters; noise is excluded. DBSCAN's higher score is based on fewer records because it marks 48 as noise, so it is not directly comparable to methods that assign every record. Do not choose a “best” algorithm from this score alone.

K-Means produces three profiles in this example:

| Descriptive profile | Records | Attendance | Submissions | Platform sessions/week |
|---|---:|---:|---:|---:|
| Consistently engaged | 80 | 88.4% | 90.5% | 8.2 |
| Steady attendance, less online activity | 81 | 86.6% | 58.4% | 1.3 |
| Irregular participation | 79 | 56.9% | 51.8% | 3.7 |

Profile names are assigned after examining summaries, never by the algorithm. These are fictional patterns generated for demonstration.

## Responsible interpretation

For real data, a cluster may help an instructor decide where a supportive check-in could be useful. It does not show why a student participates in a certain way, measure ability, or justify permanent labels or high-stakes decisions. Protect student privacy and check interpretations with course context.

## Run the full comparison

```bash
python -m pip install -r requirements.txt
python run_all.py
```

The scripts are in `algorithms/all_methods.py`. `run_all.py` saves one labelled CSV and one attendance-versus-platform plot per algorithm, plus `results/algorithm_comparison.csv`. The input file is `data/students.csv`; the dataset is shared across all methods. The `student_id` column is not used as a feature.
