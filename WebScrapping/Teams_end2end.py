#Importing libraries 
import pandas as pd
import sys
import matplotlib.pyplot as plt
import requests
from bs4 import BeautifulSoup
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# fetching data from scrapthissite
url = "https://www.scrapethissite.com/pages/forms/?page_num=2"
response = requests.get(url)
soup = BeautifulSoup(response.text,"html.parser")


# finding information that i want to extract
table_header = soup.find_all("th")
table_data = soup.find_all("td")

# cleaning data and table header for dataframe
table_header_clean = [clean_header.text.strip() for clean_header in table_header]
table_data_clean = [clean_data.text.strip() for clean_data in table_data]

#transforming data 
num_cols = len(table_header)
rows = [table_data_clean[i:i + num_cols] for i in range(0, len(table_data_clean), num_cols)] 
df = pd.DataFrame(rows, columns = table_header_clean)
df = df.drop(columns = "+ / -")
                           

# loading to csv
output = sys.argv[1]
# Save CSV
df.to_csv(output,index=False)


df["Wins"] = pd.to_numeric(df["Wins"])
df["Goals For (GF)"] = pd.to_numeric(df["Goals For (GF)"])

# going to train the model for predictions
X =df[["Goals For (GF)"]]
y = df["Wins"] 
X_train, X_test, y_train, y_test = train_test_split(X,y, test_size = 0.20, random_state = 42) 

# liner Regression will be used for model
model = LinearRegression()
model.fit(X_train,y_train)
final_predict = model.predict(X_test)

# loading information to graph 
plt.barh(df["Team Name"], df["Wins"], color="blue")
plt.show()
plt.scatter(X_test["Goals For (GF)"], final_predict, color = "red")
plt.show()

