import numpy as np
from scipy.stats import mode
import scipy
import numpy.linalg as linalg
import pandas as pd
import sklearn
import random
from time import time
from sklearn.tree import DecisionTreeClassifier,export_text,_tree
from sklearn.metrics import pairwise_distances,recall_score,f1_score
from sklearn.model_selection import train_test_split
from sklearn.utils.extmath import safe_sparse_dot
from scipy.spatial.distance import cdist,pdist,squareform
from sklearn.decomposition import PCA, TruncatedSVD
from tqdm import tqdm
from time import time

class tree:
    def __init__(self,input_max_depth,seed = 142857,target_recall = 0.95):
        self.target_recall = target_recall
        random.seed(seed)
        self.max_depth = input_max_depth
        self.text_rep = None
        
    # Build the decision tree from data and labels
    # Return the rules 
    def train(self,train_x,train_y,feature_names):
        self.cnt_y = np.unique(train_y,return_counts=True)[1]
        self.model = DecisionTreeClassifier(max_depth=self.max_depth,random_state=random.randint(1,1))
        self.model.fit(train_x,train_y)
        self.text_rep = export_text(self.model)

        tree_ = self.model.tree_
        feature_name = [
            feature_names[i] if i != _tree.TREE_UNDEFINED else "undefined!"
            for i in tree_.feature
        ]
        paths = []
        path = []
        
        def recurse(node, path, paths):
            
            if tree_.feature[node] != _tree.TREE_UNDEFINED:
                name = feature_name[node]
                threshold = tree_.threshold[node]
                p1, p2 = list(path), list(path)
                p1 += [f"({name} <= {np.round(threshold, 3)})"]
                recurse(tree_.children_left[node], p1, paths)
                p2 += [f"({name} > {np.round(threshold, 3)})"]
                recurse(tree_.children_right[node], p2, paths)
            else:
                path += [(tree_.value[node], tree_.n_node_samples[node])]
                paths += [path]
                
        recurse(0, path, paths)
        self.paths = paths  
    
    # Branch Selection
    def select_branch(self,target_class):
        # sort by target class
        samples_count = [p[-1][0][0][target_class] for p in self.paths]
        ii = list(np.argsort(samples_count))
        paths = [self.paths[i] for i in reversed(ii)]
        select_paths = []
        cnt = 0
        
        # Select those branches with the most target classes until we reach the target recall
        for path in paths:
            if cnt>= self.cnt_y[target_class]*self.target_recall:
                break
            
            cnt += path[-1][0][0][target_class]
            select_paths += [path]

        return select_paths,cnt

    
# Translate decision tree paths into SQL language
def get_rules(paths,class_names,class_names_included = None):
    rules = []
    sqls = []
    for path in paths:
        classes = path[-1][0][0]
        l = np.argmax(classes)
        c = class_names[l]
        if not (class_names_included is None or (c in class_names_included)):
            continue
        rule = "if "
        sql = ""
        for p in path[:-1]:
            if rule != "if ":
                rule += " and "
                sql += " AND "
            rule += str(p)
            sql += str(p)
        rule += " then "
        if class_names is None:
            rule += "response: "+str(np.round(path[-1][0][0][0],3))
        else:
            rule += f"class: {class_names[l]} (proba: {np.round(100.0*classes[l]/np.sum(classes),2)}%)"
        rule += f" | based on {path[-1][1]:,} samples"
        rules += [rule]
        sqls.append(f"( {sql} )")

    return " OR ".join(sqls)