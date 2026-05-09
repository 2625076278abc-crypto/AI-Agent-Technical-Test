# AI E-Commerce Data Science Intern Technical Test

## Project Overview
This repository contains the implementation of a Sentiment Classifier and a Gradient Descent Optimizer using pure Python 3.14.

## How to Run
1. Ensure you have Python 3.14 installed.
2. Place all files (`main.py`, `dataset.py`, `sentiment_classifier.py`, `optimizer.py`) in the same directory.
3. Run the main entry point:
   ```bash
   python main.py
## Algorithm description task1
First, analyze the content of task one: only use native Python, and prohibit external libraries (such as NumPy, Pandas, Scikit-Learn).
Implement a basic probabilistic classifier (such as Naive Bayes) from scratch to determine whether the user is happy or depressed based on the input short sentences. The first step is to segment and standardize the text. The second step is to build a data structure that records the number of occurrences of each unique word in the two emotion categories, as well as the total number of words in each category. The third step is to calculate the prior probability of each emotion category based on the training data distribution and calculate the conditional probability of a given word in a certain category. Finally, use the prediction function to combine the prior probability and conditional probability to calculate the final scores for the "happy" and "frustrated" categories.
## Algorithm description task2
Analysis task two content: Use only native Python, prohibiting external mathematics or optimization libraries, to calculate the minimum value of the function, that is, its lowest point. The gradient is the "fastest downhill direction", so use the first step to calculate the gradient. The second step iterates the optimization algorithm to obtain the optimal solution. Finally, considering that the optimization loop cannot run infinitely, an accuracy threshold (tolerance) is set. If the change is extremely small, it is judged to have converged and terminated early. Returns the final optimized x value, minimum cost, and number of iterations used for convergence.
## Time complexity
1.The core challenge is to implement the Laplacian smoothing technique to handle unseen words that appear in the inference stage and prevent the probability from returning to zero.
2.It is necessary to have early stopping logic. When the change in the two iterations is lower than the accuracy threshold, it is determined to be convergent, thereby balancing calculation efficiency and result accuracy.
## Test case description
TC 1.1: Successfully processed the unseen word "brilliant", verifying the effect of Laplacian smoothing in preventing the probability from returning to zero.
TC 1.2: Accurately recognize mixed emotions ("fast but useless"), proving that the model can perform precise statistical trade-offs based on word frequency weights.
TC 2.1: Accurately converges from x=0 to the theoretical minimum value of 30000, verifying the correctness of the gradient formula 2x-6.
TC 2.2: The algorithm converges in the 61st iteration and automatically triggers early stop, proving that the efficiency optimization logic successfully saves computing resources.