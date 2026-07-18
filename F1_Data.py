import fastf1
import pandas as pd
import datetime
import os
import pickle
from sklearn.linear_model import LinearRegression


CACHE_DIR = "cache"
os.makedirs(CACHE_DIR, exist_ok=True)   # fastf1 requires this dir to already exist, or enable_cache() raises
fastf1.Cache.enable_cache(CACHE_DIR)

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
        # include_testing=False skips pre-season testing "events" - they have
        # no race session/results and previously caused wasted failed fetches
        schedule = fastf1.get_event_schedule(year, include_testing=False)
        for _, ev in schedule.iterrows():
            event_date = ev['EventDate']
            event_date = event_date.date() if hasattr(event_date, 'date') else event_date
            if event_date > today:
                # Race hasn't happened yet - there are no results to fetch.
                # (fastf1 won't raise for this, it just silently returns an
                # empty results table, so we must skip it ourselves.)
                continue
            try:
                res = fetch_race_results(year, ev['RoundNumber'])
                res['Year'] = year
                res['Round'] = ev['RoundNumber']
                res['GP'] = ev['EventName']
                races.append(res)
            except Exception as e:
                print(f"  (skipped {year} round {ev['RoundNumber']}: {e})")
                continue
    if races:
        return pd.concat(races, ignore_index=True)
    else:
        return pd.DataFrame()


def train_model(data):
    """
    Encode Driver/Team identity with one-hot columns instead of arbitrary
    integer codes. Feeding integer-factorized categories (Driver #0, #1, #2...)
    straight into LinearRegression implies a numeric/ordinal relationship
    between drivers and teams that doesn't exist, and produces meaningless
    predictions. One-hot encoding removes that false ordering.
    """
    df = data.copy()
    X = pd.get_dummies(df[['Driver', 'TeamName']], columns=['Driver', 'TeamName'])
    y = df['Position']

    model = LinearRegression()
    model.fit(X, y)

    return model, df, X.columns


def save_model(model, df, feature_columns):
    with open(MODEL_FILE, "wb") as f:
        pickle.dump((model, df, feature_columns), f)


def load_model():
    if os.path.exists(MODEL_FILE):
        with open(MODEL_FILE, "rb") as f:
            return pickle.load(f)
    return None, None, None


def get_latest_known_entries(df):
    """
    fastf1 can't provide an entry list for a race that hasn't happened yet -
    sess.results simply comes back empty (0 rows, no error) instead of raising,
    which is why the original predict_future_race() silently produced no
    output for genuinely future races. Instead, use the most recent race
    actually present in the historical dataset as the best available stand-in
    for the upcoming grid.
    """
    if df.empty:
        raise ValueError("No historical race data available to infer the current grid.")
    latest_year = df['Year'].max()
    latest_round = df.loc[df['Year'] == latest_year, 'Round'].max()
    latest_race = df[(df['Year'] == latest_year) & (df['Round'] == latest_round)]
    return latest_race[['Driver', 'TeamName']].drop_duplicates(subset='Driver').reset_index(drop=True)


def predict_future_race(model, df, feature_columns, year, round_number):
    entries = get_latest_known_entries(df)

    X_new = pd.get_dummies(entries[['Driver', 'TeamName']], columns=['Driver', 'TeamName'])
    # Align to the exact columns the model was trained on. Any driver/team
    # not seen in training (e.g. a new rookie) becomes an all-zero row,
    # which LinearRegression treats as an "average" prediction rather than
    # crashing or getting a nonsense code like the original -1 fallback.
    X_new = X_new.reindex(columns=feature_columns, fill_value=0)

    preds = model.predict(X_new)
    entries = entries.copy()
    entries['PredictedPosition'] = preds
    return entries.sort_values('PredictedPosition').reset_index(drop=True)


def main():
    print("Formula 1 Race Predictor \n")

    year = int(input("Enter season year (e.g. 2024, 2025): "))
    schedule = fastf1.get_event_schedule(year, include_testing=False)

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

    else:
        print("\nFuture GP — predicting final race positions:")
        print("(based on the most recent known driver/team lineup - fastf1")
        print(" has no official entry list this far ahead of the race)")

        choice = "x"
        while choice not in ["1", "2"]:
            choice = input("Choose model option:\n1. Use saved model\n2. Retrain model\n> ").strip()

        if choice == "1":
            model, df, feature_columns = load_model()
            if model is None:
                print("No saved model found. Training new one...")
                data = build_race_dataset()
                if data.empty:
                    print("No historical race data could be loaded. Check your internet connection / cache.")
                    return
                model, df, feature_columns = train_model(data)
                save_model(model, df, feature_columns)
        else:
            print("Retraining model...")
            data = build_race_dataset()
            if data.empty:
                print("No historical race data could be loaded. Check your internet connection / cache.")
                return
            model, df, feature_columns = train_model(data)
            save_model(model, df, feature_columns)

        try:
            preds = predict_future_race(model, df, feature_columns, year, rnd)
            print("\nPredicted Race Results:")
            print("Pos | Driver          | Team")
            print("------------------------------------")
            for i, r in enumerate(preds.itertuples(), start=1):
                print(f"{i:>2}  | {r.Driver:<14} | {r.TeamName:<18}")
        except Exception as e:
            print(f"Prediction failed: {e}")


if __name__ == "__main__":
    main()
