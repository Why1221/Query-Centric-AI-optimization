import numpy as np
from scipy.stats import mode
import scipy
import numpy.linalg as linalg
import pandas as pd
import sklearn
import random
from time import time
from math import sqrt
from scipy.stats import norm
from sklearn.tree import DecisionTreeClassifier,export_text,_tree
from sklearn.metrics import pairwise_distances,recall_score,f1_score
from sklearn.model_selection import train_test_split
from sklearn.utils.extmath import safe_sparse_dot
from tqdm import tqdm
from tree import tree,get_rules
from duckdb import query
from sklearn.preprocessing import LabelEncoder

# Temporary function for get values of column
def get_column_values(df,label,column):
    return df[df["label"] == label][column].values

def convert_list_to_string(org_list, seperator=' '):
    return seperator.join(org_list)

def transform_data(array):
    for i in range(array.shape[1]):
        if isinstance(array[0,i], (int, float)):
            continue
        else:
            encoder = LabelEncoder()
            array[:,i] = encoder.fit_transform(array[:,i])
    
    mask  = np.isnan(array.astype(float))
    array[mask] = 0
    return array


class AdaptiveLayer:
    def __init__(self,dataframe,exclude_cols=None,random_option=False,sample_threshold = 20000):
        self.data = dataframe
        self.data['id'] = np.arange(len(self.data))
        all_cols = self.data.columns.tolist()
        all_cols.remove('label')
        all_cols.remove('id')
        if exclude_cols:
            all_cols = [c for c in all_cols if c not in exclude_cols]
        self.feature_names = np.array(all_cols)
        self.data_values = self.data[self.feature_names].values
        self.size = self.data.shape[0]
        self.running_id = []
        self.tree = None
        self.SQL = None
        self.strategy = None
        self.random_option = random_option
        if random_option:
            means = np.nanmean(self.data_values , axis=0)
            stds = np.std(self.data_values , axis=0 )
            mins = np.min(self.data_values , axis=0)
            maxs = np.max(self.data_values , axis=0)

            # generate the 2D array
            self.random_data = np.column_stack([np.random.normal(loc=mu, scale=sigma, size=sample_threshold) for mu, sigma in zip(means, stds)])
            # self.random_data = np.column_stack([np.random.uniform(low=mu, high=sigma, size=sample_threshold) for mu, sigma in zip(mins, maxs)])
            self.random_id = np.random.choice([0, 1], sample_threshold)
            self.sample_threshold = sample_threshold
    
    # Temporary function to load data, currently just return the dataframe
    def load_data(self):
        return self.data
    
    def get_label(self,idx):
        return self.data.iloc[idx]["label"].values
    
    def get_strategy(self):
        return self.strategy
    
    # Check the amount of group by, then decide what gruops should go through the adaptive layer
    def est_group_agg(self,group_sql,column_name,label,reps,num_sample,filter_threshold=1200,max_depth=100,recall=0.99,method = "SUM",alpha=0.05,run_option= "both"):
        df_temp = self.load_data()
        self.running_id = []
        data_temp = query(group_sql).to_df()
        filter_data = data_temp[data_temp["count"] >= filter_threshold]
        result = pd.DataFrame(columns = filter_data.columns.values[:-1].tolist()+["Estimator","CI"])
        print("Number of subproblems:{}".format(filter_data.shape[0]))
        # For each subproblem, run the adaptive layer
        for i in range(filter_data.shape[0]):
            filter_names = filter_data.columns.values[:-1]
            select_sql = "SELECT * from df_temp WHERE "
            for j in range(len(filter_names)):
                if isinstance(filter_data.iloc[i][filter_names[j]],str):
                    select_sql += filter_names[j] + " = " + "'" + str(filter_data.iloc[i][filter_names[j]])+ "'"  + " AND " 
                else:
                    select_sql += filter_names[j] + " = " + str(filter_data.iloc[i][filter_names[j]]) + " AND "
            if select_sql.endswith("AND "):
                select_sql = select_sql[:-4]
            
            df_group = query(select_sql).to_df()
            print(df_group.shape)
            print(filter_data.iloc[i].values[:-1])
            est_group,ci_group =self.est_agg(df_group,column_name,label,reps,num_sample,max_depth=max_depth,recall=recall,method = method,alpha=alpha,run_option= run_option)
            print(est_group,ci_group)
            
            # new = pd.DataFrame(columns=filter_data.columns.values[:-1].tolist()+["Estimator","CI"], data=np.append(filter_data.iloc[i].values[:-1],[est_group,ci_group]))
            # result = pd.concat([result, new], axis=0)

        return result     
    
    # The function to estimate the agg function results based on strategy 1 and strategy 2
    # column_name: The target column; label: The target label; reps: The number of sample iterations
    # num_sample: The number of samples in each iteration; method: The AGG function for strategy 1;Alpha: The confidence interval ratio
    # run_option: The option to run strategy 1 or strategy 2 or both
    def est_agg_new(self,data_input,column_name,label,reps,num_sample,max_depth=100,recall=0.99,method = "SUM",alpha=0.05,ci_threshold = 0.05,split_ratio=0.2):
        self.tree = tree(input_max_depth=max_depth,target_recall = recall)
        data_input["id"] =  np.arange(len(data_input))
        z_alpha = norm.ppf((1+alpha)/2)
        v_lst = []
        p=np.zeros(reps)
        v_arr = np.zeros(reps)
        sample_idx = np.array([])
        
        for i in range(reps):
            # Sample points in one time then run multiple times
            data_temp = query("SELECT * FROM data_input ORDER BY RANDOM() LIMIT {}".format(num_sample)).to_df()
            
            self.running_id.append(data_temp["id"].values)
            
            # Arrays for strategy 1
            v_lst.append(get_column_values(data_temp,label,column_name))
            p[i] = num_sample/data_input.shape[0]
            
            # Sample Arrays for strategy 2
            sample_idx = np.union1d(sample_idx,data_temp["id"].values)
        
        # Part for Strategy 1
        if method == "SUM":
            for i in range(reps):
                v_arr[i] = np.nansum(v_lst[i])/p[i]
        
        elif method == "MEAN":
            for i in range(reps):
                v_arr[i] = np.nanmean(v_lst[i])
        
        elif method == "COUNT":
            for i in range(reps):
                v_arr[i] = len(v_lst[i])/p[i]
            
                    
        self.v_arr = v_arr
        s1_estimator =  v_arr.mean()
        s1_conf_interval = z_alpha*v_arr.std()
        
        if s1_conf_interval/s1_estimator <= ci_threshold:
            self.strategy = "S1"
            return s1_estimator,s1_conf_interval
        
        # Part for Strategy 2
        # Do the train test split
        sample_idx = sample_idx.astype(int)
        sample_x = data_input[self.feature_names].values[sample_idx]
        sample_y = data_input["label"].values[sample_idx]
        sample_x = transform_data(sample_x)
        train_x,test_x,train_y,test_y =  train_test_split(sample_x,sample_y, test_size=split_ratio)
        if label != 0:
            # Change all other labels to 0
            train_y[train_y != label] = 0
        else:
            # Change all other labels to 1 if label is 0
            train_y[train_y != label] = 1
            
        if self.random_option:            
            random_sample = np.random.choice(np.arange(self.sample_threshold),self.sample_threshold-len(sample_idx),replace=False)
            train_x_random = self.random_data[random_sample]
            train_y_random = self.random_id[random_sample]
            
            train_x = np.concatenate((train_x,train_x_random))
            train_y = np.concatenate((train_y,train_y_random))
        
        # print("The new training data shape is:{}".format(train_x.shape))
        # Train the decision tree
        self.tree.train(train_x,train_y,self.feature_names)
        y_pred = self.tree.model.predict(test_x)
        print(recall_score(test_y,y_pred))
        if recall_score(test_y,y_pred) >= recall:
            # Estimate the decision tree error
            s2_estimator,s2_std = self.est_s2_error(data_input,label,column_name,method)
            s2_conf_interval = z_alpha*s2_std
        
        else: 
            print("Need more samples")
        
        return s2_estimator,s2_conf_interval
    
    # The function to estimate the agg function results based on strategy 1 and strategy 2
    # column_name: The target column; label: The target label; reps: The number of sample iterations
    # num_sample: The number of samples in each iteration; method: The AGG function for strategy 1;Alpha: The confidence interval ratio
    # run_option: The option to run strategy 1 or strategy 2 or both
    def est_agg(self,data_input,column_name,label,reps,num_sample,max_depth=100,recall=0.99,method = "SUM",alpha=0.05,run_option= "both"):
        self.tree = tree(input_max_depth=max_depth,target_recall = recall)
        data_input["id"] =  np.arange(len(data_input))
        z_alpha = norm.ppf((1+alpha)/2)
        v_lst = []
        p=np.zeros(reps)
        v_arr = np.zeros(reps)
        s1_estimator = None
        s1_conf_interval = None
        s2_estimator = None
        s2_conf_interval = None
        # Reset running points id
        self.running_id = []
        sample_idx = np.array([])
        
        for i in range(reps):
            # Sample points in one time then run multiple times
            data_temp = query("SELECT * FROM data_input ORDER BY RANDOM() LIMIT {}".format(num_sample)).to_df()
            
            self.running_id.append(data_temp["id"].values)
            
            # Arrays for strategy 1
            v_lst.append(get_column_values(data_temp,label,column_name))
            p[i] = num_sample/data_input.shape[0]
            
            # Sample Arrays for strategy 2
            sample_idx = np.union1d(sample_idx,data_temp["id"].values)
        
        if run_option == "both" or run_option == "S1":
            self.strategy = "S1"
            # Part for Strategy 1
            if method == "SUM":
                for i in range(reps):
                    v_arr[i] = np.nansum(v_lst[i])/p[i]
            
            elif method == "MEAN":
                for i in range(reps):
                    v_arr[i] = np.nanmean(v_lst[i])
            
            elif method == "COUNT":
                for i in range(reps):
                    v_arr[i] = len(v_lst[i])/p[i]
            
                    
            self.v_arr = v_arr
            s1_estimator =  v_arr.mean()
            s1_conf_interval = z_alpha*v_arr.std()
        
        if run_option == "both" or run_option == "S2":
            self.strategy = "S2"
            # Part for Strategy 2
            # Data for tree training
            #print(sample_idx)
            sample_idx = sample_idx.astype(int)
            train_x = data_input[self.feature_names].values[sample_idx]
            train_y = data_input["label"].values[sample_idx]
            if label != 0:
                # Change all other labels to 0
                train_y[train_y != label] = 0
            else:
                # Change all other labels to 1 if label is 0
                train_y[train_y != label] = 1
                
            if self.random_option:            
                random_sample = np.random.choice(np.arange(self.sample_threshold),self.sample_threshold-len(sample_idx),replace=False)
                train_x_random = self.random_data[random_sample]
                train_y_random = self.random_id[random_sample]
                
                train_x = np.concatenate((train_x,train_x_random))
                train_y = np.concatenate((train_y,train_y_random))
            
            # print("The new training data shape is:{}".format(train_x.shape))
            # Train the decision tree
            train_x = transform_data(train_x)
            self.test_data = train_x
            self.test_label = train_y
            self.tree.train(train_x,train_y,self.feature_names)
            
            # Estimate the decision tree error
            s2_estimator,s2_std = self.est_s2_error(data_input,label,column_name,method)
            s2_conf_interval = z_alpha*s2_std

        if s1_estimator is not None:
            print("S1: {} +/- {}".format(s1_estimator,s1_conf_interval))
        if s2_estimator is not None:
            print("S2: {} +/- {}".format(s2_estimator,s2_conf_interval))
        # Choose the best strategy
        if run_option == "both":
            if  s2_conf_interval/s2_estimator <= s1_conf_interval/s1_estimator:
                estimator = s2_estimator
                conf_interval = s2_conf_interval
                self.strategy = "S2"
            else:
                estimator = s1_estimator
                conf_interval = s1_conf_interval
                self.strategy  = "S1"
        elif run_option == "S1":
            estimator = s1_estimator
            conf_interval = s1_conf_interval
        elif run_option == "S2":
            estimator = s2_estimator
            conf_interval = s2_conf_interval

        return estimator,conf_interval
    
    # Estimate the cost of strategy 2 for select queries
    # label: The target label
    # reps: The number of sample iterations
    # num_sample: The number of samples in each iteration
    # sample_test: The number of samples for testing
    def s2_est_cost(self,label,num_sample,sample_test,reps = 10,max_depth=100,recall=0.99):
        self.tree = tree(input_max_depth=max_depth,target_recall = recall)
        # Reset running points id
        self.running_id = []
        df_temp = self.load_data()
        df_test = query("SELECT * FROM df_temp ORDER BY RANDOM() LIMIT {}".format(sample_test)).to_df()
        self.running_id.append(df_test["id"].values)
        num_est_prev = 0 
        remain_ids = np.arange(self.size)
        sample_ids = np.array([])
        for i in range(reps):
            sample_id = np.random.choice(remain_ids,num_sample,replace=False)
            remain_ids = np.setdiff1d(remain_ids,sample_id)
            self.running_id.append(sample_id)
            
            sample_ids = np.concatenate((sample_ids,sample_id.astype(int))).astype(int)
            train_x = self.data.loc[sample_ids,self.feature_names].values
            train_y = self.data.loc[sample_ids,"label"].values
           
            if label != 0:
                # Change all other labels to 0
                train_y[train_y != label] = 0
            else:
                # Change all other labels to 1 if label is 0
                train_y[train_y != label] = 1
            
            self.tree.train(train_x,train_y,self.feature_names)
            
            num_samples = (i+1)*num_sample
            
            select_paths,num_select = self.tree.select_branch(label)
            # print(select_paths)
            self.SQL = get_rules(select_paths,self.feature_names)
            df_temp_test = query("SELECT * from df_test WHERE "+ self.SQL).to_df()
            self.running_id.append(df_temp_test["id"].values)
            cnt_test =df_temp_test.loc[df_temp_test['target'] == label].shape[0]
            num_est_label = cnt_test/sample_test*self.size
            if (num_est_label <= num_est_prev) and i >= 3:
                break
            
            # print("Difference with 1:{}".format((cnt-cnt_test/sample_test*100000)/cnt))
            
            self.num_sql = df_temp_test.shape[0]/sample_test*self.size
            num_est_prev = num_est_label
            
            
        return self.num_sql+num_samples-num_select+sample_test
    
    # Execute the SQL query
    def get_s2_result(self):
        return query("SELECT * from df WHERE "+ self.SQL).to_df()
    
    def est_s2_error(self,data_input,label,column,method = "SUM"):
        train_x = data_input.loc[:,self.feature_names].values
        values = data_input.loc[:,column].values
        values = np.nan_to_num(values)
        train_x = transform_data(train_x)
        self.probs = self.tree.model.predict_proba(train_x)
        # self.probs = 0.5*np.ones((self.size,2))
        classes = self.tree.model.classes_
        if len(classes) == 1:
            # Only one class seen during training
            if classes[0] == label:
                probs = self.probs[:, 0]
            else:
                probs = np.zeros(len(train_x))
        elif label == 0:
            probs = self.probs[:,0]
        else:
            probs = self.probs[:,1]
        
        if method == "SUM":
            mean = np.inner(probs,values)
            temp_arr = np.multiply(probs,1-probs)
            var =  np.inner(values,temp_arr)

        elif method == "COUNT":
            mean = np.nansum(probs)
            var = np.inner((1-probs),probs)
        
        elif method == "MEAN":
            mean = np.nansum(np.multiply(probs,values))/np.nansum(probs)
            var = np.nansum(np.multiply(probs,values**2))/np.nansum(probs) - mean**2
        
        elif method == "MIN":
            id = np.argsort(values)
            probs_temp = 1-probs
            cum_probs = np.cumsum(probs_temp[id])
            values_final = values[id]
            probs_temp = cum_probs[:-1]
            probs_temp = np.insert(probs_temp,0,1)
            probs_final = np.inner(probs,probs_temp)
            mean = np.inner(probs_final,values_final)
            var = np.inner(probs_final,values_final**2) - mean**2
            
        
        elif method == "MAX":
            id = np.argsort(values)[::-1]
            probs_temp = 1-probs
            cum_probs = np.cumsum(probs_temp[id])
            values_final = values[id]
            probs_temp = cum_probs[:-1]
            probs_temp = np.insert(probs_temp,0,1)
            probs_final = np.inner(probs,probs_temp)
            mean = np.inner(probs_final,values_final)
            var = np.inner(probs_final,values_final**2) - mean**2
        
        return mean,sqrt(var)
