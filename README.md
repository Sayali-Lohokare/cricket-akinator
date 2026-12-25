# Cricket Akinator

**A Decision Tree that guesses the cricketer you are thinking of, trained on answers from 210 real survey responses.**

![Python](https://img.shields.io/badge/Python-3-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Decision%20Tree-orange)
![pandas](https://img.shields.io/badge/pandas-data%20cleaning-150458)
![Status](https://img.shields.io/badge/status-complete-brightgreen)

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YOUR-USERNAME/cricket-akinator/blob/main/Guess_the_Cricketer.ipynb)

---

## Overview

You think of a cricketer. The program asks yes / no / don't know questions, one at a time, and after a few questions it names the player.

The guessing is done by a **Decision Tree classifier**. It was not trained on facts alone. I built a fact sheet of 30 cricketers, then ran a Google Form survey in which real people picked a cricketer and answered 20 questions about that player. The tree learned from those 210 responses.

| | |
|---|---|
| **Theme** | Guess the Cricketer |
| **Items (cricketers)** | 30 |
| **Questions** | 20 (yes / no / don't know) |
| **Survey responses** | 210 (at least 6 per cricketer) |
| **Final model** | Decision Tree, entropy, `max_depth=8` |
| **Final test accuracy** | 0.667 (28 of 42 test rows) |

## Demo

A real session with the trained model (the player was Anil Kumble):

```text
====================================================
   CRICKET AKINATOR
   Think of a cricketer. I'll read your mind!
====================================================

Question 1
Is the player Indian (plays or played for India, men or women)? (yes / no / dk): yes

Question 2
Is the player mainly a batter? (yes / no / dk): dk

Question 3
Does the player bowl spin? (yes / no / dk): yes

Question 4
Has the player captained their country in an international match? (yes / no / dk): yes

Question 5
Has the player played for Mumbai Indians? (yes / no / dk): no

Question 6
Does the player bowl fast? (yes / no / dk): no

Hmm... let me think...

I think you are thinking of...  **Anil Kumble**
   (I asked 6 questions, confidence 100%)

Am I right? (yes / no): yes
Got you!
```

## How it works

```mermaid
flowchart LR
    A["Fact sheet<br/>30 players x 20 questions"] --> D
    B["Google Form<br/>210 responses"] --> C["Clean<br/>Yes=1, No=0, Don't know=0.5"]
    C --> D["Decision Tree<br/>entropy, max_depth=8"]
    D --> E["play()<br/>asks questions and guesses the player"]
```

1. **Fact sheet.** One row per cricketer, a 1 or 0 for each of the 20 questions, and a `source_url`.
2. **Survey.** A Google Form asks "Which cricketer are you thinking of?" and then the 20 questions with Yes / No / Don't know. It collects no names or emails.
3. **Cleaning.** Answers become numbers and the columns get short names that match the fact sheet.
4. **Model.** A Decision Tree learns which questions separate the players best.
5. **Game.** `play()` walks the tree one question at a time and prints its guess.

## Data

### Fact sheet (`data/Fact_Sheet.csv`)

30 cricketers (Indian and international, men and women) and 20 yes / no questions. Some questions are judgement calls, such as "known by a famous nickname", so the rule for each question is documented in the fact sheet.

<details>
<summary>The 20 questions</summary>

| Column | Question |
|---|---|
| `is_indian` | Is the player Indian (plays or played for India, men or women)? |
| `is_woman` | Is the player a woman? |
| `active` | Is the player still playing international cricket in at least one format? |
| `batter` | Is the player mainly a batter? |
| `fast_bowler` | Does the player bowl fast? |
| `spinner` | Does the player bowl spin? |
| `keeper` | Is the player a wicketkeeper? |
| `all_rounder` | Is the player an all-rounder? |
| `captain` | Has the player captained their country in an international match? |
| `left_handed` | Does the player bat left-handed? |
| `opener` | Is the player an opening batter? |
| `world_cup_winner` | Has the player won a World Cup (ODI or T20)? |
| `played_csk` | Has the player played for Chennai Super Kings? |
| `played_rcb` | Has the player played for Royal Challengers Bengaluru? |
| `played_mi` | Has the player played for Mumbai Indians? |
| `test_100_plus` | Has the player played 100 or more Test matches? |
| `born_before_1990` | Was the player born before 1990? |
| `has_film` | Has a film, biopic or documentary been made about the player? |
| `famous_nickname` | Is the player known by a famous nickname? |
| `national_award` | Has the player received a major Indian national award? |

</details>

### Survey (`data/survey_raw.csv`)

- 210 responses from real people, all kept after cleaning.
- Every cricketer has between 6 and 11 responses.
- About 19% of all answers were "Don't know".
- The form collects no names or emails.

### Cleaning

| Step | Detail |
|---|---|
| Words to numbers | Yes = 1, No = 0, Don't know = 0.5 |
| Column names | Long form questions renamed to the short names above |
| Broken rows | Rows with a blank cricketer, or with every answer "Don't know", are removed. **0 rows** were removed from 210. |
| Output | `data/survey_clean.csv` |

## Model

- **Target:** the cricketer. **Features:** the 20 question columns.
- **Split:** 80% train (168 rows) and 20% test (42 rows), with `test_size=0.2`, `random_state=42` and `stratify=y` so every cricketer appears in both parts.
- **Search:** two split criteria (gini, entropy) times four depth limits (3, 5, 8, no limit).

| Criterion | `max_depth` | Train accuracy | Test accuracy |
|---|---|---|---|
| gini | 3 | 0.280 | 0.143 |
| gini | 5 | 0.619 | 0.405 |
| gini | 8 | 0.935 | 0.548 |
| gini | None | 1.000 | 0.548 |
| entropy | 3 | 0.262 | 0.190 |
| entropy | 5 | 0.685 | 0.524 |
| **entropy** | **8** | **0.994** | **0.667** |
| entropy | None | 1.000 | 0.667 |

The final model is **entropy with `max_depth=8`**. Removing the depth limit gives the same test accuracy, so the simpler tree is kept. The gap between train (0.994) and test (0.667) shows that the tree overfits the training rows to some extent. The final tree has 129 nodes (65 leaves).

![Top four levels of the decision tree, with node numbers](images/decision_tree_top4.png)

### What the tree learned

The first question the tree asks is **"Is the player Indian?"**. It splits the 168 training rows into 100 and 68.

| Most useful questions | Importance | Least useful questions | Importance |
|---|---|---|---|
| `is_indian` | 0.169 | `played_csk` | 0.003 |
| `active` | 0.130 | `fast_bowler` | 0.009 |
| `batter` | 0.113 | `born_before_1990` | 0.013 |
| `is_woman` | 0.072 | `famous_nickname` | 0.014 |
| `left_handed` | 0.067 | `has_film` | 0.015 |

### Fact sheet vs survey

A second tree was trained only on the 30 fact-sheet rows and scored on the same 42 survey test rows.

| Tree | Trained on | Test accuracy |
|---|---|---|
| Fact-sheet tree | 30 fact-sheet rows | 0.333 |
| Survey tree (final) | 168 survey rows | 0.667 |

The survey tree is twice as accurate. The fact sheet is a perfect answer key, but real people make mistakes and say "Don't know", and only the survey tree saw that during training.

## The game

`play(model, feature_names)` walks the fitted tree by hand using `model.tree_`:

1. Start at the root node.
2. Ask the question stored at that node (`tree_.feature`).
3. Convert the answer to a number (No = 0, Don't know = 0.5, Yes = 1). If it is at or below the node's threshold (`tree_.threshold`), go left, otherwise go right.
4. Stop at a leaf (`children_left == -1`). The guess is the player with the largest share in that leaf (`tree_.value`).

It also prints full question sentences, numbers the questions, shows the confidence of the guess (the largest class share in the leaf) and offers to play again.

```python
guess = play(final, question_cols)   # type: yes, no or dk
```

## Limitations

- The test set has only 42 rows, so one row is worth about 2.4 points of accuracy.
- A 5-fold cross-validation gave about 0.53, so the real accuracy is probably lower than the 0.667 from the single split.
- There are only about 7 survey responses per cricketer, and the answers are noisy.
- The tree treats "Don't know" as the number 0.5, and some nodes send it the same way as "No".
- The game only knows these 30 cricketers.

## My learnings

I wrote a lesson-by-lesson Q&A while building this project, covering each step from loading the data to the game loop, in my own words: [My learnings from project (PDF)](My%20learnings%20from%20project.pdf)

## Ideas for improvement

- Add country questions such as "Is the player Australian?" and "Is the player English?". The only country question today is `is_indian`, so the 11 non-Indian players are separated mainly by role.
- Remove the least useful questions (`famous_nickname`, `has_film`).
- Collect more survey responses per cricketer.
- Handle "Don't know" by following both branches of a node and combining the results.

## Repository structure

```text
cricket-akinator/
├── README.md
├── requirements.txt
├── My_learnings_from_project.pdf   # lesson-wise questions and answers
├── Guess_the_Cricketer.ipynb   # cleaning, model, results and the game
├── data/
│   ├── Fact_Sheet.csv          # 30 cricketers x 20 questions + source_url
│   ├── survey_raw.csv          # Google Form export (210 responses)
│   └── survey_clean.csv        # cleaned survey (created by the notebook)
└── images/
    └── decision_tree_top4.png
```

## Getting started

```bash
git clone https://github.com/YOUR-USERNAME/cricket-akinator.git
cd cricket-akinator
pip install -r requirements.txt
jupyter notebook Guess_the_Cricketer.ipynb
```

Run the cells from top to bottom. The notebook cleans the survey, trains the tree, shows the results and defines `play()`. When you are done, start the game with:

```python
guess = play(final, question_cols)
```

You can also open the notebook in Google Colab with the badge at the top. The notebook reads its files from `/content/`, so upload `data/Fact_Sheet.csv` and `data/survey_raw.csv` to the Colab session first (it creates `survey_clean.csv` itself). To run it on your own computer, change the three `/content/...` paths in the notebook to `data/...`.

## Author

**Sayali Lohokare**
GitHub: [@sayali-lohokare](https://github.com/sayali-lohokare)
