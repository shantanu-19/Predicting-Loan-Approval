import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
from dataset import load_data

OUTPUT_DIR = "ml/output"

def run_eda():
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
        
    df = load_data()
    
    print("Dataset Information:")
    print(df.info())
    print("\nMissing Values:")
    print(df.isnull().sum())
    
    # 1. Approval rates by gender, income (grouped), employment status
    plt.figure(figsize=(15, 5))
    
    plt.subplot(1, 3, 1)
    sns.countplot(x='Gender', hue='Loan_Status', data=df)
    plt.title('Approval Rate by Gender')
    
    plt.subplot(1, 3, 2)
    sns.countplot(x='Self_Employed', hue='Loan_Status', data=df)
    plt.title('Approval Rate by Employment Status')
    
    plt.subplot(1, 3, 3)
    sns.countplot(x='Credit_History', hue='Loan_Status', data=df)
    plt.title('Approval Rate by Credit History')
    
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'approval_rates.png'))
    plt.close()
    
    # 2. Boxplots for numerical features
    plt.figure(figsize=(15, 5))
    
    plt.subplot(1, 3, 1)
    sns.boxplot(x='Loan_Status', y='ApplicantIncome', data=df)
    plt.title('Applicant Income by Loan Status')
    
    plt.subplot(1, 3, 2)
    sns.boxplot(x='Loan_Status', y='CoapplicantIncome', data=df)
    plt.title('Coapplicant Income by Loan Status')
    
    plt.subplot(1, 3, 3)
    sns.boxplot(x='Loan_Status', y='LoanAmount', data=df)
    plt.title('Loan Amount by Loan Status')
    
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'numerical_boxplots.png'))
    plt.close()
    
    # 3. Correlation matrix
    numeric_df = df.select_dtypes(include=['number'])
    plt.figure(figsize=(8, 6))
    sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm', fmt=".2f")
    plt.title('Correlation Matrix of Numerical Features')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'correlation_matrix.png'))
    plt.close()

    print(f"EDA plots saved to {OUTPUT_DIR}")

if __name__ == "__main__":
    run_eda()
