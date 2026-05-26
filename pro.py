from datetime import datetime
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler

from sklearn.cluster import KMeans
import setuptools
from yellowbrick.cluster import KElbowVisualizer
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA


import scipy.cluster.hierarchy as sch
from sklearn.cluster import AgglomerativeClustering

df = pd.read_csv("marketing_campaign.csv",sep='\t')
df['Income'] = df['Income'].fillna( df['Income'].mean())
#print(df.isnull().sum())
# Formating
df['Dt_Customer'] = pd.to_datetime(
    df['Dt_Customer'],
    format='%d-%m-%Y'
)

df['Customer_Days'] = (
    pd.to_datetime('today') - df['Dt_Customer']
).dt.days

df = df.drop('Dt_Customer', axis=1)

#Encoding - one hot
df = pd.get_dummies(df,drop_first=True,dtype=int)
current_year = datetime.now().year
df['Age'] = current_year - df['Year_Birth']
df = df.drop('Year_Birth',axis=1)
#print(df.info())

# Features
X = df.drop(['ID'],axis=1)

scale = StandardScaler()
scaled_X = scale.fit_transform(X)

# Clustering
model = KMeans(random_state=42)
visualizer = KElbowVisualizer(model,k=(1,10),force_model=True)
visualizer.fit(scaled_X)
#visualizer.show()
plt.close()

model_1 = KMeans(n_clusters=3,random_state=42)
label_1 = model_1.fit_predict(scaled_X)
df['cluster_1'] = label_1
#print(df)
score_1 = silhouette_score(scaled_X,label_1)
print("Score: ",score_1)
print()
cluster_names = {
    0:"Mid_value",
    1:"Premium",
    2:"Budget_Oriented"
}
df['cluster_names'] = df['cluster_1'].map(cluster_names)
print(
df[['cluster_1','cluster_names']]
.drop_duplicates()
)
print()
print(df.drop('cluster_1',axis=1).groupby('cluster_names').mean())

pca = PCA(n_components=2)
pca_data = pca.fit_transform(scaled_X)

pca_df = pd.DataFrame(
    pca_data,
    columns=['PCA1','PCA2']
)
pca_df['cluster'] = label_1

plt.figure(figsize=(10,6))
sns.scatterplot(x=pca_df['PCA1'],y=pca_df['PCA2'],hue='cluster', data=pca_df)
plt.title("Customer Clusters")
plt.savefig("Customer Clusters_PCA_Graph")
plt.show()

# cluster count visualization

sns.countplot(x='cluster_names',data=df)
plt.title("Customer Cluster Distribution")
plt.savefig("Customer Cluster Distribution")
plt.show()

# Compare important features
sns.boxplot(
    x='cluster_names',
    y='Income',
    data=df
)

plt.title('Income Distribution Across Clusters')
plt.savefig("Income Distribution Across Clusters")
plt.show()

# Compare cluster spending

sns.boxplot(
    x="cluster_names",
    y="MntWines",
    data=df
)
plt.title("Wine Spending Across Clusters")
plt.savefig("Wine Spending Across Clusters")
plt.show()

# Comparing customer purchasing behavior

sns.boxplot(
    x="cluster_names",
    y="NumWebPurchases",
    data=df
)
plt.title("Web Purchases Across Clusters")
plt.savefig("Web Purchases Across Clusters")
plt.show()

# Analyze campaign response

sns.barplot(
    x="cluster_names",
    y="Response",
    data=df
)
plt.title("Campaign responses")
plt.savefig("Campaign responses")
plt.show()
print()

# Model-2. Hierarchical

sch.dendrogram(sch.linkage(scaled_X,method="ward"))
plt.title("Hierarchical_dendrogram")
#plt.show()

model_2 = AgglomerativeClustering(n_clusters=2,linkage='ward')
label_2 = model_2.fit_predict(scaled_X)
df['cluster_2'] = label_2
#print(df.head())

score = silhouette_score(scaled_X,label_2)
print("score_Hie= ",score)

# Project Save-
df.to_csv("final_customer_segments.csv", index=False)




