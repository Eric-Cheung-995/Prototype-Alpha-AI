# AI Experiments

This repository contains a set of experimental learning systems built to explore how models behave under different training conditions and problem types.

## Overview

This project is not a production-ready AI system.  
It is an experimental environment I'm using to test learning behavior, generalization, and training strategies.

The system uses a shared model, training pipeline, and testing framework applied to different problems.

---

## Experiments

### 1. Image Recognition
- Recognizes simple shapes and digits (triangle, circle, square, 1–3)
- I can get it to recognize more with more training 
- Explores how models handle different image sizes and color variations.  
- I decided to expand into multiple ways of displaying the same number instead of different numbers the same way
- Mostly successful.  Can do image recognition of different styles.  But if it's too different, it will get it wrong.

---

### 2. Sequence Prediction (Failed)
- Attempts to predict sequences such as Fibonacci
- Memorizes trained sequences rather than recognize the logic
- Fails to deduce the sequence if it isn't in the training data

Example:
Input: 1,1,2,3,5 → Predicts: 8
- The above is a fibonacci sequence in the training   
Input: 1,1,2,3,5,8 → Fails to predict 13
- The above is a fibonacci that isn't in the training

The experiment is a failure because it's just memorizing, not learning logic.

---

### 3. Adaptive HTML Extraction (Active)
- Learns to remove HTML tags while preserving text
- Uses dynamically generated training data (Java-based generator)
- Automatically increases difficulty based on accuracy

Example:
Input:   <h3><section>perfect</section></h3> notifications ENGINE  
Target:  perfect notifications ENGINE  
Output:  perfect m notifications crossINE  



#### Key Features

- Java Jar dynamically creates random html of specified difficulty. This prevents memorization by changing the training material.  
- During training, if the AI meets a certain threshold in performance, it automatically increases the difficulty level
- Experimental and iterative development approach

---
#Note
- The HTML stripping AI is not included here due to size constraints 

-
## How to Run

This project is experimental and not fully standardized.

To run:

```bash
python test.py
