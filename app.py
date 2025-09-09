#!/usr/bin/env python
# coding: utf-8

# ## https://www.analyticsvidhya.com/blog/2020/01/link-prediction-how-to-predict-your-future-connections-on-facebook/

# In[26]:


#!pip install node2vec


# In[27]:


import pandas as pd
import numpy as np
import random
import networkx as nx
from tqdm import tqdm
import re
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix

from sklearn.metrics import plot_confusion_matrix
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report


# In[28]:


# load nodes details
#with open("fb-pages-food.nodes") as f:
#    fb_nodes = f.read().splitlines() 

# load edges (or links)
with open("fb-pages-food.edges") as f:
    fb_links = f.read().splitlines() 

#len(fb_nodes), len(fb_links)
len(fb_links)


# In[29]:


# captture nodes in 2 separate lists
node_list_1 = []
node_list_2 = []

for i in tqdm(fb_links):
    node_list_1.append(i.split(',')[0])
    node_list_2.append(i.split(',')[1])

fb_df = pd.DataFrame({'node_1': node_list_1, 'node_2': node_list_2})


# In[30]:


fb_df.head()


# In[31]:


# create graph
G = nx.from_pandas_edgelist(fb_df, "node_1", "node_2", create_using=nx.Graph())

# plot graph
plt.figure(figsize=(10,10))

pos = nx.random_layout(G, seed=23)
nx.draw(G, with_labels=False,  pos = pos, node_size = 40, alpha = 0.6, width = 0.7)

plt.show()


# In[32]:



# combine all nodes in a list
node_list = node_list_1 + node_list_2

# remove duplicate items from the list
node_list = list(dict.fromkeys(node_list))

# build adjacency matrix
adj_G = nx.to_numpy_matrix(G, nodelist = node_list)


# In[33]:


adj_G.shape


# In[34]:


# get unconnected node-pairs
all_unconnected_pairs = []

# traverse adjacency matrix
offset = 0
for i in tqdm(range(adj_G.shape[0])):
    for j in range(offset,adj_G.shape[1]):
        if i != j:
            if nx.shortest_path_length(G, str(i), str(j)) <=2:
                if adj_G[i,j] == 0:
                    all_unconnected_pairs.append([node_list[i],node_list[j]])

    offset = offset + 1


# In[35]:


len(all_unconnected_pairs)


# In[36]:


node_1_unlinked = [i[0] for i in all_unconnected_pairs]
node_2_unlinked = [i[1] for i in all_unconnected_pairs]

data = pd.DataFrame({'node_1':node_1_unlinked, 
                     'node_2':node_2_unlinked})

# add target variable 'link'
data['link'] = 0


# In[37]:


initial_node_count = len(G.nodes)

fb_df_temp = fb_df.copy()

# empty list to store removable links
omissible_links_index = []

for i in tqdm(fb_df.index.values):
  
  # remove a node pair and build a new graph
    G_temp = nx.from_pandas_edgelist(fb_df_temp.drop(index = i), "node_1", "node_2", create_using=nx.Graph())
  
  # check there is no spliting of graph and number of nodes is same
    if (nx.number_connected_components(G_temp) == 1) and (len(G_temp.nodes) == initial_node_count):
        omissible_links_index.append(i)
        fb_df_temp = fb_df_temp.drop(index = i)


# In[38]:


len(omissible_links_index)


# In[39]:



# create dataframe of removable edges
fb_df_ghost = fb_df.loc[omissible_links_index]

# add the target variable 'link'
fb_df_ghost['link'] = 1

data = data.append(fb_df_ghost[['node_1', 'node_2', 'link']], ignore_index=True)


# In[40]:


data['link'].value_counts()


# In[41]:


# Feature Extraction


# In[42]:


# drop removable edges
fb_df_partial = fb_df.drop(index=fb_df_ghost.index.values)

# build graph
G_data = nx.from_pandas_edgelist(fb_df_partial, "node_1", "node_2", create_using=nx.Graph())


# In[43]:


from node2vec import Node2Vec

# Generate walks
node2vec = Node2Vec(G_data, dimensions=100, walk_length=16, num_walks=50)

# train node2vec model
n2w_model = node2vec.fit(window=7, min_count=1)


# In[44]:


x = [(n2w_model.wv[str(i)]+n2w_model.wv[str(j)]) for i,j in zip(data['node_1'], data['node_2'])]


# In[45]:


xtrain, xtest, ytrain, ytest = train_test_split(np.array(x), data['link'], 
                                                test_size = 0.3, 
                                                random_state = 35)


# ## Linear Regression

# In[59]:


clf = LogisticRegression(class_weight="balanced")
clf.fit(xtrain, ytrain)
predictions = clf.predict_proba(xtest)
y_pred = predictions[:,1]

print("roc_auc_score")
print(roc_auc_score(ytest, y_pred))

y_pred [y_pred >= 0.5] = 1
y_pred [y_pred < 0.5] = 0

print("plot_confusion_matrix")
plot_confusion_matrix(clf, xtest, ytest)  

print(classification_report(ytest, y_pred))


# ## RandomForestClassifier

# In[60]:


from sklearn.ensemble import RandomForestClassifier
clf = RandomForestClassifier(max_depth=2, random_state=0)

clf.fit(xtrain, ytrain)
predictions = clf.predict_proba(xtest)
y_pred = predictions[:,1]

print("roc_auc_score")
print(roc_auc_score(ytest, y_pred))

y_pred [y_pred >= 0.5] = 1
y_pred [y_pred < 0.5] = 0

print("plot_confusion_matrix")
plot_confusion_matrix(clf, xtest, ytest)  

print(classification_report(ytest, y_pred))


# ## Stacking

# In[65]:


from sklearn.ensemble import StackingClassifier

estimators = [
    ('rf1', RandomForestClassifier(n_estimators=10, random_state=10)),
    ('rf2', RandomForestClassifier(n_estimators=10, random_state=20)),
    ('rf3', RandomForestClassifier(n_estimators=10, random_state=30)),
    ('rf4', RandomForestClassifier(n_estimators=10, random_state=40))]

clf = StackingClassifier(
    estimators=estimators, final_estimator=MLPClassifier(random_state=1, max_iter=300)
)

clf.fit(xtrain, ytrain)
predictions = clf.predict_proba(xtest)
y_pred = predictions[:,1]

print("roc_auc_score")
print(roc_auc_score(ytest, y_pred))

y_pred [y_pred >= 0.5] = 1
y_pred [y_pred < 0.5] = 0

print("plot_confusion_matrix")
plot_confusion_matrix(clf, xtest, ytest)  

print(classification_report(ytest, y_pred))


# In[ ]:




