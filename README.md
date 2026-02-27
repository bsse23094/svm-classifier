# Hard Margin SVM - Geometry of Maximum Margin

## Overview

This project implements a Hard Margin Support Vector Machine (SVM) classifier to explore the geometric principles of maximum margin classification. The implementation demonstrates key SVM concepts including constraint verification, support vector identification, and the impact of data transformation on geometric margin.

## Learning Objectives

- Understand the maximum margin principle in linear classification
- Implement and train a hard-margin SVM classifier
- Compute and verify margin constraints on training data
- Identify support vectors and analyze their role in the decision boundary
- Investigate geometric sensitivity to data scaling and point removal

## Project Structure

```
lab_3/
├── svm_classifier.py      # Main SVM implementation and experiments
├── dataset.png            # Visualization of training data
├── svm_boundary.png       # Decision boundary with support vectors
└── README.md              # This file
```

## Theory Background

### Hard Margin SVM

The hard margin SVM solves the optimization problem:

```
minimize: (1/2) * ||w||²
subject to: y_i * (w^T x_i + b) ≥ 1  for all training points
```

### Geometric Margin

The geometric margin width between the two margin boundaries is:

```
margin = 2 / ||w||
```

### Support Vectors

Support vectors are training points that satisfy the margin equality:

```
y_i * (w^T x_i + b) = 1
```

These points directly determine the optimal separating hyperplane. Non-support vectors can be moved without affecting the solution.

## Implementation Details

### Functions

**`generate_dataset(n=100, seed=42)`** - Creates a linearly separable 2D dataset with two Gaussian clusters.

**`train_linear_svm(X, y)`** - Trains a linear SVM using scikit-learn with high regularization parameter (C=1e6) to enforce hard margin.

**`extract_parameters(model)`** - Extracts weight vector w and bias b from the trained model and prints the norm of w.

**`compute_margins(X, y, w, b)`** - Computes the functional margin y * (w^T x + b) for all training points.

**`verify_constraints(margins)`** - Checks if all computed margins satisfy the hard constraint (≥ 1).

**`compute_margin_width(w)`** - Calculates the geometric margin width using the formula 2/||w||.

**`analyze_support_vectors(model, X, y, w, b)`** - Identifies support vector indices and verifies margin equality for these points.

**`remove_one_support_vector(model, X, y)`** - Removes the first support vector from the dataset for sensitivity analysis.

**`scale_dataset(X, factor)`** - Scales all features by a constant factor to study the effect on margin.

## Experiments Conducted

### 1. Dataset Generation and Training
- Generated 100 linearly separable 2D points (50 per class)
- Trained hard-margin linear SVM on the full dataset
- Extracted model parameters (weight vector and bias)

### 2. Constraint Verification
- Computed functional margins for all training points
- Verified that all margins satisfy y_i(w^T x_i + b) ≥ 1
- Confirmed hard-margin constraints are satisfied

### 3. Support Vector Analysis
- Identified support vectors (points on the margin boundaries)
- Located exactly 2 support vectors in the training data
- Verified that support vectors satisfy margin equality (y_i(w^T x_i + b) = 1)
- Generated visualization highlighting support vectors and decision boundaries

### 4. Support Vector Removal
- Removed one support vector from the training set
- Retrained the model on 99 points
- Observed change in margin width compared to original model
- Results show geometric sensitivity to training data changes

### 5. Scaling Experiment
- Scaled all features by factor of 10
- Trained new model on scaled data
- Observed 10x increase in geometric margin
- Verified classification predictions remain identical
- Demonstrates that margin is scale-dependent while decision function is scale-invariant

## Results

### Training Results
- Dataset shape: (100, 2)
- Class distribution: 50 negative samples, 50 positive samples
- ||w|| = 0.3965 (norm of weight vector)
- Minimum margin: 0.9999 (essentially 1.0, satisfying hard constraints)
- Geometric margin width: 5.0439

### Support Vectors
- Number of support vectors: 2
- Indices: [3, 73]
- Support vector margins: [0.9999, 1.0000]

### Sensitivity Analysis
- Margin after removing SV: 5.1625
- Change: +2.35%
- Demonstrates that support vectors determine the solution

### Scaling Experiment
- Original margin: 5.0439
- Scaled margin (10x scale): 50.4395
- Margin ratio: 10.0000x
- Prediction consistency: 100%
- Confirms theoretical expectation: margin scales with data while decisions remain unchanged

## Visualizations

### dataset.png
Shows the distribution of the training dataset with two linearly separable classes (blue and red points).

### svm_boundary.png
Displays:
- Training points (blue for class -1, red for class +1)
- Support vectors highlighted with green circles
- Decision boundary (black solid line)
- Margin boundaries (gray dashed lines at distance 1/||w|| from decision boundary)

## Key Insights

1. **Support Vector Centrality**: Only 2 out of 100 training points (the support vectors) determine the solution. This demonstrates the sparsity property of SVMs.

2. **Margin-Scale Relationship**: The geometric margin is inversely proportional to the norm of the weight vector. Scaling features increases margin proportionally.

3. **Scale-Invariant Decisions**: While margin changes with scaling, the decision function sign remains constant, ensuring identical predictions.

4. **Hard Constraints**: All training points satisfy the hard margin constraint (y_i(w^T x_i + b) ≥ 1), confirming successful linear separability.

## Requirements

- Python 3.x
- NumPy
- Matplotlib
- scikit-learn

## Usage

```bash
python svm_classifier.py
```

The script will:
1. Generate the training dataset
2. Train the SVM model
3. Extract and display model parameters
4. Verify hard margin constraints
5. Analyze support vectors
6. Conduct scaling and removal experiments
7. Generate visualization plots

## Author

Machine Learning Lab - Hard Margin SVM Experiments

## Date

February 27, 2026
