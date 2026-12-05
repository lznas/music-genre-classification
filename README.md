---
layout: page
title: ""
permalink: /
feature_image: "/music-genre-classification/assets/header.avif"
feature_text: |
  <div style="background: rgba(20, 17, 14, 0.65); padding: 35px; border-radius: 12px;">
    <h1 style="color: #FFF4E0;">Decoding the Beat</h1>
    <p style="color: #FFF4E0;">Can Machine Learning Recognize Music Genres?</p>
    <p style="color: #E8C79A;">A Spotify Data Science Project</p>
  </div>
---

**By Angelina Tran**

## Introduction
Humans can often recognize a music genre within seconds of 
listening to a song. But can a machine do the same using 
only numerical audio characteristics?

Music genres are often distinguished by characteristics such as 
rhythm, energy, tempo, vocals, and instrumentation. However, 
different genres can share similar musical characteristics, 
making genre classification a challenging task.

This project explores the Spotify Music Tracks dataset, 
which originally contains 114,000 observations. I focus on 
five music genres: EDM, hip-hop, pop, rock, and classical.

Understanding how audio characteristics distinguish music 
genres could have applications in music recommendation 
systems, automated playlist organization, and music discovery.

### Dataset Overview

- **Original dataset:** 114,000 observations
- **Cleaned dataset:** 4,749 observations
- **Selected genres:** 5
- **Prediction task:** Multiclass classification

The following columns are relevant to my investigation:

| Column | Description |
| --- | --- |
| track_genre | Genre assigned to the song |
| danceability | Suitability of a song for dancing |
| energy | Perceived intensity and activity |
| acousticness | Likelihood that a song is acoustic |
| instrumentalness | Likelihood that a song contains no vocals |
| valence | Musical positiveness |
| tempo | Estimated beats per minute (BPM) |
| speechiness | Presence of spoken words |
| loudness | Overall loudness in decibels |
| liveness | Presence of live performance characteristics |
| duration_ms | Duration of the song in milliseconds |

**Central Research Question:** Can machine learning accurately 
classify music genres using measurable audio characteristics 
alone, without human listening or prior knowledge of the artist?


## Data Cleaning and Exploratory Data Analysis

### Data Cleaning

The original Spotify dataset contains 114,000 observations across 114 music genres. I focused on five genres: EDM, hip-hop, pop, rock, and classical, because they represent a variety of musical styles, rhythms, vocal characteristics, and instrumentation.

After filtering the dataset, I obtained 5,000 observations. I then removed 251 duplicate track ID occurrences to prevent repeated recordings from influencing the analysis or appearing in both the training and testing sets. For tracks associated with multiple genre labels, I retained the first occurrence.

I also converted song duration from milliseconds to minutes and preserved missing tempo values for further investigation.

The final cleaned dataset contains **4,749 observations and 23 columns**.

### Cleaned DataFrame

Below are the first five rows of the cleaned dataset, displaying selected columns for readability.

| Track Name | Genre | Danceability | Acousticness | Tempo |
|---|---|---:|---:|---:|
| Zara Zara | classical | 0.643 | 0.593 | NaN |
| Kajra Re | classical | 0.484 | 0.365 | NaN |
| Zara Zara - Lofi | classical | 0.608 | 0.581 | 140.109 |
| Vaseegara | classical | 0.695 | 0.596 | NaN |
| Zara Zara - LoFi Chill | classical | 0.583 | 0.581 | 118.226 |

### Univariate Analysis

#### Distribution of Energy

<iframe src="assets/energy-distribution.html" width="100%" height="450" frameborder="0"></iframe>

The distribution of energy scores extends toward lower values, with a mean of approximately 0.586 and a median of 0.649. Energy scores vary considerably across the dataset, potentially reflecting differences in musical intensity across genres.

#### Distribution of Danceability

<iframe src="assets/danceability-distribution.html" width="100%" height="450" frameborder="0"></iframe>

Danceability has a mean of approximately 0.587 and a median of 0.609. Compared to energy, danceability has a lower standard deviation, indicating that danceability scores are less variable across the selected songs.

### Bivariate Analysis

#### Energy Distribution Across Music Genres

<iframe src="assets/energy-by-genre.html" width="100%" height="450" frameborder="0"></iframe>

EDM has the highest average energy score of 0.756, while classical music has the lowest average energy score of 0.195. Hip-hop, pop, and rock demonstrate overlapping energy distributions.

These differences suggest that energy may be a useful characteristic for distinguishing music genres and motivate further hypothesis testing.

#### Danceability vs. Energy

<iframe src="assets/danceability-energy.html" width="100%" height="450" frameborder="0"></iframe>

The overall correlation between danceability and energy is approximately 0.500, indicating a moderate positive linear relationship.

However, the relationship varies across genres.

| Genre | Correlation |
|---|---:|
| Classical | 0.319 |
| EDM | -0.014 |
| Hip-hop | -0.045 |
| Pop | 0.307 |
| Rock | -0.016 |

The overall correlation may be partly driven by differences between genres rather than a consistent relationship within each genre. Furthermore, the substantial overlap between genres suggests that multiple audio characteristics may be necessary for accurate classification.

### Interesting Aggregates

The following table compares the average audio characteristics of each genre.

| Genre | Danceability | Energy | Acousticness | Instrumentalness | Valence | Speechiness |
|---|---:|---:|---:|---:|---:|---:|
| Classical | 0.382 | 0.195 | 0.917 | 0.608 | 0.379 | 0.051 |
| EDM | 0.648 | 0.756 | 0.115 | 0.040 | 0.465 | 0.070 |
| Hip-hop | 0.736 | 0.683 | 0.196 | 0.011 | 0.551 | 0.130 |
| Pop | 0.620 | 0.592 | 0.371 | 0.007 | 0.509 | 0.078 |
| Rock | 0.543 | 0.680 | 0.208 | 0.021 | 0.540 | 0.050 |

#### Audio Feature Profiles Across Genres

<iframe src="assets/audio-feature-heatmap.html" width="100%" height="400" frameborder="0"></iframe>

The heatmap reveals distinctive audio profiles across the five genres.

- Classical has the highest acousticness and instrumentalness.
- EDM has the highest energy.
- Hip-hop has the highest danceability and speechiness.
- Pop and rock share several characteristics with other contemporary genres.

These findings motivate the development of machine learning models that combine multiple audio features rather than relying on a single characteristic.

---

## Assessment of Missingness

### Missing Values

After cleaning the dataset, tempo was the only variable containing missing values.

| Missingness Summary | Value |
|---|---:|
| Total observations | 4,749 |
| Missing tempo values | 956 |
| Available tempo values | 3,793 |
| Percentage missing | 20.13% |

### NMAR Analysis

Tempo missingness could potentially be Not Missing at Random (NMAR) if the audio analysis system has difficulty detecting unusually slow or fast tempos, meaning that missingness depends on the unobserved tempo itself.

Alternatively, missingness could depend on observed audio characteristics such as energy or acousticness. This would be consistent with a Missing at Random (MAR) mechanism if these observed variables sufficiently explain the missingness.

Additional information about Spotify's tempo estimation algorithm, beat detection confidence, and rhythmic complexity could help explain why tempo values are missing.

### Missingness Dependency: Energy

I investigated whether tempo missingness depends on a song's energy score.

<iframe src="assets/tempo-missingness.html" width="100%" height="450" frameborder="0"></iframe>

Songs with missing tempo values have an average energy score of approximately 0.469, compared to 0.615 for songs with available tempo values.

**Null Hypothesis:** The distribution of energy is the same for songs with missing and non-missing tempo values.

**Alternative Hypothesis:** The energy distributions differ between the two groups.

**Test Statistic:** Absolute difference in mean energy.

**Significance Level:** 0.05.

<iframe src="assets/tempo-energy.html" width="100%" height="450" frameborder="0"></iframe>

After conducting 1,000 permutations, I obtained an observed statistic of 0.1462 and an estimated p-value of 0.000999.

Since the p-value is below 0.05, I reject the null hypothesis. There is statistically significant evidence that tempo missingness is associated with energy.

### Missingness Dependency: Song Duration

I also investigated whether tempo missingness depends on song duration.

**Null Hypothesis:** The distribution of song duration is the same for songs with missing and non-missing tempo values.

**Alternative Hypothesis:** The duration distributions differ between the two groups.

**Test Statistic:** Absolute difference in mean song duration.

**Significance Level:** 0.05.

<iframe src="assets/tempo-duration.html" width="100%" height="450" frameborder="0"></iframe>

The observed difference in mean song duration is approximately 0.0749 minutes, with an estimated p-value of 0.2677.

Since the p-value is greater than 0.05, I fail to reject the null hypothesis. There is insufficient statistical evidence that tempo missingness depends on song duration.

### Missingness Conclusion

| Comparison Variable | P-value |
|---|---:|
| Energy | 0.000999 |
| Danceability | 0.000999 |
| Acousticness | 0.000999 |
| Instrumentalness | 0.000999 |
| Valence | 0.000999 |
| Speechiness | 0.000999 |
| Loudness | 0.000999 |
| Popularity | 0.011988 |
| Song duration | 0.267732 |

These exploratory comparisons suggest that tempo missingness is associated with several observed characteristics. Therefore, MAR is a reasonable working assumption, although NMAR cannot be ruled out.

Rather than removing the affected observations, I will handle missing tempo values during model preprocessing.

---

## Hypothesis Testing

### Research Question

Do average energy scores differ across EDM, hip-hop, pop, rock, and classical music?

The exploratory analysis revealed noticeable differences in energy across genres. I conducted a permutation test to investigate whether these differences are statistically significant.

**Null Hypothesis (H₀):** Energy scores are exchangeable across the five music genres under the null, with no systematic differences in mean energy.

**Alternative Hypothesis (H₁):** At least one genre has a different mean energy score.

**Test Statistic:** ANOVA F-statistic.

**Significance Level:** 0.05.

The F-statistic compares variation between genre means to variation within genres, making it appropriate for comparing multiple groups.

I conducted 10,000 permutations by randomly shuffling genre labels while preserving the original energy scores and group sizes.

<iframe src="assets/hypothesis-test.html" width="100%" height="450" frameborder="0"></iframe>

### Results

| Statistic | Result |
|---|---:|
| Observed F-statistic | 1741.237 |
| Number of permutations | 10,000 |
| Estimated p-value | 0.0001 |
| Significance level | 0.05 |
| Decision | Reject the null hypothesis |

None of the simulated F-statistics were as large as the observed statistic. The observed value is outside the displayed range of the permutation distribution.

Since the p-value is below 0.05, I reject the null hypothesis. Under the permutation test's exchangeability assumption, the results provide strong statistical evidence of differences in energy across genres.

This suggests that energy may be a useful predictor of music genre. However, the results do not establish that every genre differs from every other genre or that energy alone is sufficient for accurate classification.

---

## Framing a Prediction Problem

The goal of this project is to predict a song's genre based solely on its numerical audio characteristics.

| Component | Description |
|---|---|
| Response variable | track_genre |
| Prediction type | Multiclass classification |
| Number of classes | 5 |
| Primary evaluation metric | Macro F1-score |
| Secondary evaluation metric | Accuracy |

At the time of prediction, I assume that the song has been recorded and its audio characteristics have already been extracted, but its genre is unknown.

I exclude track IDs, artist names, song titles, album names, and popularity because the objective is to classify songs based on their audio characteristics rather than their identities or listening activity.

### Evaluation Metrics

I selected macro F1-score as the primary evaluation metric because it combines precision and recall and gives equal importance to all five music genres, regardless of their sample sizes.

Accuracy is used as a secondary evaluation metric to measure the overall proportion of correct predictions.

Both the baseline and final models are evaluated using the same held-out test set.

---

## Baseline Model

### Logistic Regression

I selected Logistic Regression as my baseline classification model because it provides a straightforward and interpretable starting point for predicting music genres.

The model uses five audio features:

- Danceability
- Energy
- Acousticness
- Instrumentalness
- Valence

All five features are quantitative. The model contains zero ordinal features and zero nominal features, so categorical encoding is not necessary.

### Preprocessing and Training

The baseline model uses an sklearn pipeline that combines median imputation, standardization, and Logistic Regression.

I used an 80/20 stratified train-test split, resulting in 3,799 training observations and 950 testing observations. Stratification preserves approximately the same genre proportions across both datasets.

Preprocessing parameters were learned from the training set only.

### Baseline Performance

| Evaluation Metric | Score |
|---|---:|
| Accuracy | 56.21% |
| Macro F1-score | 0.5516 |

The baseline accuracy exceeds the expected accuracy of 20% from uniformly random guessing across five genres. However, there is substantial room for improvement.

<iframe src="assets/baseline-confusion.html" width="100%" height="500" frameborder="0"></iframe>

Classical music was the easiest genre to classify, achieving an F1-score of 0.89. Pop was the most difficult genre to classify, with an F1-score of 0.32.

Pop songs were frequently misclassified as other contemporary genres, potentially because of overlapping audio characteristics.

These results motivate the development of a more flexible classification model that incorporates additional and engineered audio features.

---

## Final Model

### Random Forest Classification

I selected a Random Forest classifier as my final model because it can capture nonlinear relationships and interactions between audio characteristics.

Unlike Logistic Regression, Random Forest combines multiple decision trees to learn more complex decision boundaries.

### Additional Audio Features

I incorporated four additional quantitative audio characteristics:

| Feature | Reason for Inclusion |
|---|---|
| Tempo | Captures differences in rhythmic speed |
| Speechiness | Helps distinguish music containing spoken words |
| Loudness | Captures differences in overall sound intensity |
| Liveness | Captures differences in recording and performance styles |

### Feature Engineering

I created two additional features to capture interactions between existing audio characteristics.

**Rhythmic Intensity = Danceability × Energy**

This feature captures the combination of danceability and energy. It may help distinguish rhythm-driven genres such as EDM and hip-hop.

**Acoustic Instrumentalness = Acousticness × Instrumentalness**

This feature captures the combination of acoustic sound and the absence of vocals. It may help distinguish classical music from genres that rely more heavily on vocals or electronic production.

Based on the missingness analysis, I also included a tempo missingness indicator alongside median imputation.

Feature engineering, imputation, and Random Forest classification were implemented within a single sklearn pipeline.

### Hyperparameter Tuning

I used GridSearchCV with five-fold cross-validation to evaluate 24 combinations of hyperparameters using macro F1-score as the optimization metric.

| Hyperparameter | Best Value |
|---|---:|
| n_estimators | 200 |
| max_depth | None |
| min_samples_split | 2 |
| min_samples_leaf | 1 |

The selected model achieved a cross-validation macro F1-score of approximately **0.7493**.

### Final Model Performance

<iframe src="assets/model-comparison.html" width="100%" height="450" frameborder="0"></iframe>

| Model | Accuracy | Macro F1-score |
|---|---:|---:|
| Logistic Regression | 56.21% | 0.5516 |
| Random Forest | 75.05% | 0.7458 |
| Improvement | 18.84 percentage points | 0.1942 |

The Random Forest classifier substantially outperformed the baseline model. Its test macro F1-score was also close to its cross-validation score, suggesting reasonably consistent performance on unseen observations from this dataset.

### Confusion Matrix

<iframe src="assets/final-confusion.html" width="100%" height="550" frameborder="0"></iframe>

Classification performance improved across every music genre.

| Genre | Baseline F1 | Final F1 |
|---|---:|---:|
| Classical | 0.89 | 0.92 |
| EDM | 0.52 | 0.75 |
| Hip-hop | 0.54 | 0.71 |
| Pop | 0.32 | 0.57 |
| Rock | 0.48 | 0.78 |

Rock experienced the largest improvement, while pop remained the most difficult genre to classify despite substantial improvement.

### Feature Importance

<iframe src="assets/feature-importance.html" width="100%" height="500" frameborder="0"></iframe>

Acousticness, danceability, loudness, and speechiness were the four highest-ranked features in the Random Forest model.

The engineered rhythmic intensity feature ranked fifth, while acoustic instrumentalness ranked ninth. These rankings suggest that the model uses interactions between musical characteristics when making classification decisions.

However, feature importance does not establish causation or prove that individual features independently improve predictive performance.

Overall, the Random Forest model demonstrates that measurable audio characteristics contain substantial information about music genres, although they do not completely capture the complexity of music.

---

## Fairness Analysis

### Research Question

Does the Random Forest classifier perform equally well when classifying classical and pop music?

In this project, fairness refers to comparable predictive performance across music genres rather than demographic fairness.

I selected classical and pop because they achieved the highest and lowest F1-scores, respectively, in the final model.

### Classification Performance by Genre

<iframe src="assets/fairness-comparison.html" width="100%" height="450" frameborder="0"></iframe>

| Genre | Correct Classification Rate |
|---|---:|
| Classical | 91.44% |
| EDM | 77.89% |
| Hip-hop | 71.07% |
| Pop | 54.44% |
| Rock | 78.28% |

Classical music has the highest correct classification rate, while pop has the lowest.

### Hypothesis Testing

**Null Hypothesis (H₀):** The model has the same probability of correctly classifying classical and pop songs.

**Alternative Hypothesis (H₁):** The model has different probabilities of correctly classifying classical and pop songs.

**Evaluation Metric:** Recall, representing the proportion of songs belonging to a genre that are correctly classified.

**Test Statistic:** Absolute difference in recall between classical and pop music.

**Significance Level:** 0.05.

The observed absolute difference in recall is approximately 0.3701, corresponding to a difference of 37.01 percentage points.

I conducted a permutation test with 10,000 permutations by randomly shuffling the genre labels while preserving the correct and incorrect classification outcomes.

<iframe src="assets/fairness-permutation.html" width="100%" height="450" frameborder="0"></iframe>

### Fairness Analysis Results

| Statistic | Result |
|---|---:|
| Classical recall | 91.44% |
| Pop recall | 54.44% |
| Observed difference | 0.3701 |
| Estimated p-value | 0.0001 |
| Significance level | 0.05 |
| Decision | Reject the null hypothesis |

Since the p-value is below 0.05, I reject the null hypothesis. There is strong statistical evidence that classification performance differs between classical and pop music.

A possible explanation is that classical music has relatively distinctive audio characteristics, while pop shares characteristics with EDM, hip-hop, and rock.

Since classical and pop were selected after examining the model's performance, this analysis is exploratory and does not establish unfair treatment or algorithmic bias.

### Overall Project Conclusion

This project investigated whether machine learning can recognize music genres using measurable audio characteristics alone.

The final Random Forest classifier achieved an accuracy of 75.05%, substantially improving upon the Logistic Regression baseline accuracy of 56.21%.

These results demonstrate that machine learning can identify music genres with reasonable accuracy using numerical audio characteristics. However, overlapping musical characteristics make certain genres, particularly pop, more difficult to distinguish.

Future work could explore additional audio representations, such as spectral characteristics, rhythmic complexity, and information extracted from raw audio signals, to further improve music genre classification.
