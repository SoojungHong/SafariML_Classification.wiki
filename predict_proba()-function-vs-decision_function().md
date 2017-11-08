1. predict_proba() is a method of a (soft) classifier outputting the probability of the instance being in each of the classes.

1.1 Python example 
You can call predict_proba() to get the list of probabilities that the classifier assigned to each instance for each class:

>>> forest_clf.predict_proba([some_digit])
array([[ 0.1,  0. ,  0. ,  0.1,  0. ,  0.8,  0. ,  0. ,  0. ,  0. ]])

2. decision_function() finds the distance to the separating hyperplane. For example, a(n) SVM classifier finds hyperplanes separating the space into areas associated with classification outcomes. This function, given a point, finds the distance to the separators.
