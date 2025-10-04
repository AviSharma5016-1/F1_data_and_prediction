import fastf1
import pandas as pd
import datetime
import os
import pickle
from sklearn.linear_model import LinearRegression


fastf1.Cache.enable_cache("cache")

MODEL_FILE = "race_model.pkl"




def fetch_race_results(year, round_number):
    sess = fastf1.get_session(year, round_number, 'R')  # 'R' = Race
    sess.load()
    res = sess.results[['FullName', 'TeamName', 'Position', 'Time']].copy()
    res = res.rename(columns={'FullName': 'Driver'})
    res = res.dropna(subset=['Position'])
    res['Position'] = res['Position'].astype(int)

   
    def format_time(t):
        if pd.isna(t):
            return "DNF"
        try:
            return str(t).split(" days ")[-1]  
        except Exception:
            return str(t)

    res['RaceTime'] = res['Time'].apply(format_time)
    return res.sort_values('Position')




def build_race_dataset(years_back=3):
    today = datetime.date.today()
    races = []
    for year in range(today.year - years_back, today.year + 1):
        schedule = fastf1.get_event_schedule(year)
        for _, ev in schedule.iterrows():
            try:
                res = fetch_race_results(year, ev['RoundNumber'])
                res['Year'] = year
                res['GP'] = ev['EventName']
                races.append(res)
            except Exception:
                continue
    if races:
        return pd.concat(races, ignore_index=True)
    else:
        return pd.DataFrame()


def train_model(data):
    df = data.copy()
    df['DriverCode'] = pd.factorize(df['Driver'])[0]
    df['TeamCode'] = pd.factorize(df['TeamName'])[0]

    X = df[['DriverCode', 'TeamCode']]
    y = df['Position']

    model = LinearRegression()
    model.fit(X, y)

    return model, df


def save_model(model, df):
    with open(MODEL_FILE, "wb") as f:
        pickle.dump((model, df), f)

def load_model():
    if os.path.exists(MODEL_FILE):
        with open(MODEL_FILE, "rb") as f:
            return pickle.load(f)
    return None, None


def predict_future_race(model, df, year, round_number):
    sess = fastf1.get_session(year, round_number, 'R')
    sess.load()
    entries = sess.results[['FullName', 'TeamName']].copy()
    entries = entries.rename(columns={'FullName': 'Driver'}).dropna()

    driver_map = {d: i for i, d in enumerate(df['Driver'].unique())}
    team_map = {t: i for i, t in enumerate(df['TeamName'].unique())}

    entries['DriverCode'] = entries['Driver'].map(driver_map).fillna(-1).astype(int)
    entries['TeamCode'] = entries['TeamName'].map(team_map).fillna(-1).astype(int)

    X_new = entries[['DriverCode', 'TeamCode']]
    preds = model.predict(X_new)
    entries['PredictedPosition'] = preds.round().astype(int)

    return entries.sort_values('PredictedPosition')




def main():
    print("Formula 1 Race Predictor \n")

    
    year = int(input("Enter season year (e.g. 2024, 2025): "))
    schedule = fastf1.get_event_schedule(year)

    
    print("\nAvailable GPs:")
    for _, row in schedule.iterrows():
        print(f"{row['RoundNumber']:>2}: {row['EventName']} ({row['EventDate'].date()})")

    rnd = int(input("\nSelect round number: "))
    gp_info = schedule[schedule['RoundNumber'] == rnd].iloc[0]
    gp_name = gp_info['EventName']
    gp_date = gp_info['EventDate'].date()

    print(f"\nYou selected: Round {rnd} — {gp_name} on {gp_date}")

    
    if datetime.date.today() > gp_date:
        try:
            race_res = fetch_race_results(year, rnd)
            print("\nOfficial Race Results:")
            print("Pos | Driver          | Team               | Time/Gap")
            print("--------------------------------------------------------------")
            for _, r in race_res.iterrows():
                print(f"{r['Position']:>2}  | {r['Driver']:<14} | {r['TeamName']:<18} | {r['RaceTime']}")
        except Exception as e:
            print(f"Could not fetch race results: {e}")

    #
    else:
        print("\nFuture GP — predicting final race positions:")

        choice = "x"
        while choice not in ["1", "2"]:
            choice = input("Choose model option:\n1. Use saved model\n2. Retrain model\n> ").strip()

        if choice == "1":
            model, df = load_model()
            if model is None:
                print("No saved model found. Training new one...")
                data = build_race_dataset()
                model, df = train_model(data)
                save_model(model, df)
        else:
            print("Retraining model...")
            data = build_race_dataset()
            model, df = train_model(data)
            save_model(model, df)

        try:
            preds = predict_future_race(model, df, year, rnd)
            print("\nPredicted Race Results:")
            print("Pos | Driver          | Team")
            print("------------------------------------")
            for i, r in enumerate(preds.itertuples(), start=1):
                print(f"{i:>2}  | {r.Driver:<14} | {r.TeamName:<18}")
        except Exception as e:
            print(f"Prediction failed: {e}")


if __name__ == "__main__":
    main()
