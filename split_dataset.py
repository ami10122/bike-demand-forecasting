import os
import sys

import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_station_hour_eval_data import make_station_hour_test_format


def split_data():
    raw_data_path = os.path.join('dataset', 'train_set.csv')
    train_out_path = os.path.join('dataset', 'local_train_set.csv')
    public_val_path = os.path.join('dataset', 'public_val_targets.csv')
    private_val_path = os.path.join('dataset', 'private_val_labels.csv')
    public_test_path = os.path.join('dataset', 'public_test_targets.csv')
    private_test_path = os.path.join('dataset', 'private_test_labels.csv')

    if not os.path.exists(raw_data_path):
        print(f"Error: Source file not found at: {raw_data_path}")
        print("Please make sure you downloaded train_set.csv and placed it inside the dataset/ folder.")
        return

    print("Loading the original dataset (this might take a few seconds)...")
    df = pd.read_csv(raw_data_path, low_memory=False)
    print(f"  {len(df):,} ride-level rows loaded")

    # 1. Aggregate ALL rides into station-hour format first (official pipeline).
    #    No hour cap, no hour-of-day filter → includes zero-demand rows for every
    #    station-hour in each station's active window.
    print("Aggregating all rides into station-hour format (official pipeline, all hours)...")
    all_public, all_private = make_station_hour_test_format(
        df,
        max_eval_hours_by_city=None,
        keep_hours=None,
    )
    public_cols = list(all_public.columns)
    private_cols = list(all_private.columns)

    # Merge into one table: public features + private columns (demand, station_id, etc.)
    # Only bring in columns from private that aren't already in public (except the join key).
    extra_private_cols = ['id'] + [c for c in private_cols if c not in public_cols]
    all_data = all_public.merge(
        all_private[extra_private_cols],
        on='id',
        how='left',
        validate='one_to_one',
    )
    print(f"  {len(all_data):,} total station-hour rows")

    # 2. Separate city3 rows — all go to the test set
    df_city3 = all_data[all_data['city'] == 'city 3']
    df_main = all_data[all_data['city'] != 'city 3']  # city1 and city2 only

    # 3. Split station-hour data: 80% train / 10% validation / 10% test (stratified by city)
    print("Splitting station-hour data (80% train, 10% val, 10% test + all city3 → test)...")
    df_main_remaining, df_main_test = train_test_split(
        df_main,
        test_size=0.10,
        random_state=42,
        stratify=df_main['city'],
    )
    train_df, val_df = train_test_split(
        df_main_remaining,
        test_size=10 / 90,
        random_state=42,
        stratify=df_main_remaining['city'],
    )
    test_df = pd.concat([df_city3, df_main_test], ignore_index=True)

    # 4. Save training set: all columns (features + demand) in one file
    train_df.to_csv(train_out_path, index=False)

    # 5. Save validation and test: split back into public (features) and private (labels)
    val_df[public_cols].to_csv(public_val_path, index=False)
    val_df[private_cols].to_csv(private_val_path, index=False)
    test_df[public_cols].to_csv(public_test_path, index=False)
    test_df[private_cols].to_csv(private_test_path, index=False)

    print("\nSplit completed successfully!")
    print(f"1. Local train file:         {train_out_path} ({len(train_df):,} rows)")
    print(f"   mean demand: {train_df['demand'].mean():.4f}")
    print(f"   zero-demand rows: {(train_df['demand'] == 0).sum():,} ({(train_df['demand'] == 0).mean():.1%})")
    print(f"2. Validation eval files:")
    print(f"   ├─ public_val_targets:    {public_val_path} ({len(val_df):,} rows)")
    print(f"   └─ private_val_labels:    {private_val_path} ({len(val_df):,} rows)")
    print(f"3. Test eval files:")
    print(f"   ├─ public_test_targets:   {public_test_path} ({len(test_df):,} rows)")
    print(f"   └─ private_test_labels:   {private_test_path} ({len(test_df):,} rows)")

    print("\nCity distribution in the training set:")
    print(train_df['city'].value_counts())

    print("\nCity distribution in the validation set:")
    print(val_df['city'].value_counts())

    print("\nCity distribution in the test set:")
    print(test_df['city'].value_counts())


if __name__ == '__main__':
    split_data()
