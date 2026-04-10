import pandas as pd

def load_data(path):
    df = pd.read_csv(path)
    print("Dataset loaded successfully!")
    print("Total rows:", len(df))
    return df


def preprocess(df):
    print("\nHandling missing values...")

    # ========================
    # HANDLE MISSING VALUES
    # ========================
    df['holiday'] = df['holiday'].fillna("None")
    df['weather_main'] = df['weather_main'].fillna("Unknown")
    df['weather_description'] = df['weather_description'].fillna("Unknown")

    df = df.dropna(subset=['traffic_volume'])

    print("Missing values handled correctly!")

    # ========================
    # DATA UNDERSTANDING
    # ========================
    print("\nDataset Info:")
    print(df.info())

    print("\nStatistical Summary:")
    print(df.describe())

    # ========================
    # FEATURE ENGINEERING
    # ========================
    df['date_time'] = pd.to_datetime(df['date_time'])

    df['hour'] = df['date_time'].dt.hour
    df['day'] = df['date_time'].dt.day
    df['month'] = df['date_time'].dt.month

    print("\nTime features created!")

    # ========================
    # TARGET CREATION
    # ========================
    def categorize(volume):
        if volume < 2000:
            return "Low"
        elif volume < 4000:
            return "Medium"
        else:
            return "High"

    df['traffic_level'] = df['traffic_volume'].apply(categorize)

    print("\nTraffic levels created!")
    print(df[['traffic_volume', 'traffic_level']].head())

    return df


if __name__ == "__main__":
    df = load_data("data/traffic.csv")
    df = preprocess(df)

    print("\nFirst 5 rows:")
    print(df.head())