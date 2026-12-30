from pathlib import Path
from pprint import pprint
from zipfile import ZipFile
from urllib.request import urlretrieve

import numpy as np
import pandas as pd
import pyreadstat

# ============================================================
# PATHS / SETTINGS
# ============================================================
SCRIPT_DIR = Path(__file__).resolve().parent
RAW_DIR = SCRIPT_DIR.parent / "data" / "raw"
DEFAULT_OUTDIR = SCRIPT_DIR.parent / "data"

ZIP_PATH = RAW_DIR / "LLCP2015XPT.zip"
XPT_PATH = RAW_DIR / "LLCP2015.XPT"

OUTPUT_PATH = DEFAULT_OUTDIR / "health_indicators.parquet"


BRFSS_URL = (
    "https://www.cdc.gov/brfss/annual_data/2015/files/"
    "LLCP2015XPT.zip"
)

# ============================================================
# VARIABLES
# ============================================================

RAW_VARIABLES = [
    "DIABETE3",
    "_RFHYPE5",
    "TOLDHI2",
    "_CHOLCHK",
    "_BMI5",
    "SMOKE100",
    "CVDSTRK3",
    "_MICHD",
    "PA1MIN_",     # minutes of physical activity/week
    "_FRUTSUM",    # fruit servings/day (hundredths)
    "_VEGESUM",    # vegetable servings/day (hundredths)
    "_RFDRHV5",
    "HLTHPLN1",
    "MEDCOST",
    "GENHLTH",
    "MENTHLTH",
    "PHYSHLTH",
    "DIFFWALK",
    "SEX",
    "_AGE80",       # single-year age (top-coded at 80), numeric
    "EDUCA",        # education level
    "INCOME2",      # income category
]

# ============================================================
# DOWNLOAD
# ============================================================


def download_brfss():
    """
    Download and extract the official CDC BRFSS 2015
    SAS Transport (.XPT) file.
    """

    RAW_DIR.mkdir(parents=True, exist_ok=True)

    if XPT_PATH.exists():
        print("\nBRFSS 2015 XPT file already exists.")
        print(f"Using: {XPT_PATH}")
        return

    print("\nDownloading official CDC BRFSS 2015 data...")
    print(f"URL: {BRFSS_URL}")

    zip_path = RAW_DIR / "LLCP2015XPT.zip"

    urlretrieve(BRFSS_URL, zip_path)

    print(f"Downloaded: {zip_path}")

    print("\nInspecting downloaded ZIP...")

    with ZipFile(zip_path, "r") as zip_file:

        members = zip_file.namelist()

        print("\nFiles inside ZIP:")

        for member in members:
            print(" -", member)

        # Find the XPT file.
        xpt_members = [
            member
            for member in members
            if member.strip().lower().endswith(".xpt")
        ]

        if not xpt_members:
            raise FileNotFoundError(
                "The downloaded CDC ZIP does not contain an XPT file. "
                f"Files found: {members}"
            )

        xpt_member = xpt_members[0]

        print(f"\nFound XPT file: {xpt_member}")

        # Extract the XPT file.
        with zip_file.open(xpt_member) as source:
            with open(XPT_PATH, "wb") as target:
                target.write(source.read())

    print(f"\nExtracted XPT file:")
    print(XPT_PATH)



# ============================================================
# PULL RAW VARIABLES
# ============================================================

def pull():
    """
    Download/read the official CDC BRFSS 2015 dataset and
    return only the variables needed for the diabetes
    health-indicators dataset.

    """

    print("\nDownloading CDC BRFSS 2015 dataset...")

    download_brfss()

    # pyreadstat allows us to read only the variables we need.
    # This is important because the complete BRFSS 2015 file
    # contains hundreds of variables.
    df, metadata = pyreadstat.read_xport(
        str(XPT_PATH),
        usecols=RAW_VARIABLES
    )

    return df

# ============================================================
# CLEAN / TRANSFORM
# ============================================================

def clean(df):
    """
    Clean the selected BRFSS variables.

    CDC special response codes such as 7, 9, 77, and 99 are
    converted to NaN only where those codes actually represent
    Don't Know / Refused / Missing for that variable.

    We do NOT globally replace 7/9/99 because those values can
    be legitimate values for other variables.
    """

    df = df.copy()

    print("\n======== CLEANING DATA ========")

    # --------------------------------------------------------
    # TARGET: DIABETE3
    # --------------------------------------------------------
    #
    # CDC:
    # 1 = Yes, diabetes
    # 2 = Yes, but only during pregnancy
    # 3 = No
    # 4 = Pre-diabetes / borderline
    # 7 = Don't know / Not sure
    # 9 = Refused
    #
    # Diabetes_012 convention:
    # 0 = No diabetes
    # 1 = Prediabetes
    # 2 = Diabetes
    #
    # Pregnancy-only diabetes is treated as 0 in the original
    # three-class diabetes indicator convention.

    df["DIABETE3"] = df["DIABETE3"].replace({
        7: np.nan,
        9: np.nan,
    })

    df["Diabetes_012"] = df["DIABETE3"].map({
        1: 2,       # diabetes
        2: 0,       # pregnancy-only diabetes
        3: 0,       # no diabetes
        4: 1,       # prediabetes
    })


    # --------------------------------------------------------
    # HIGH BLOOD PRESSURE
    # --------------------------------------------------------
    #
    # _RFHYPE5:
    # 1 = No
    # 2 = Yes
    # 9 = Don't know/refused/missing
    #
    # Convert to:
    # 0 = No
    # 1 = Yes

    df["_RFHYPE5"] = df["_RFHYPE5"].replace({
        9: np.nan,
    })

    df["HighBP"] = df["_RFHYPE5"].map({
        1: 0,
        2: 1,
    })


    # --------------------------------------------------------
    # HIGH CHOLESTEROL
    # --------------------------------------------------------
    #
    # TOLDHI2:
    # 1 = Yes
    # 2 = No
    # 7 = Don't know
    # 9 = Refused

    df["TOLDHI2"] = df["TOLDHI2"].replace({
        7: np.nan,
        9: np.nan,
    })

    df["HighChol"] = df["TOLDHI2"].map({
        1: 1,
        2: 0,
    })


    # --------------------------------------------------------
    # CHOLESTEROL CHECK
    # --------------------------------------------------------
    #
    # _CHOLCHK:
    # 1 = checked within past 5 years
    # 2 = not checked within past 5 years
    # 3 = never checked
    # 9 = don't know/refused/missing
    #
    # We collapse 2 and 3 to 0/negative for cholesterol check.

    df["_CHOLCHK"] = df["_CHOLCHK"].replace({
        9: np.nan,
    })

    df["CholCheck"] = df["_CHOLCHK"].map({
        1: 1,
        2: 0,
        3: 0,
    })


    # --------------------------------------------------------
    # BMI
    # --------------------------------------------------------
    #
    # _BMI5 is the CDC-calculated BMI stored as BMI * 100.
    #
    # Example:
    # _BMI5 = 2750 -> BMI = 27.50
    #
    # 9999 represents missing/refused.
    #
    # We convert it to actual BMI rather than leaving the
    # encoded integer representation.

    df["_BMI5"] = df["_BMI5"].replace({
        9999: np.nan,
    })

    df["BMI"] = df["_BMI5"] / 100.0


    # --------------------------------------------------------
    # SMOKER
    # --------------------------------------------------------
    #
    # SMOKE100:
    # 1 = Yes
    # 2 = No
    # 7 = Don't know
    # 9 = Refused

    df["SMOKE100"] = df["SMOKE100"].replace({
        7: np.nan,
        9: np.nan,
    })

    df["Smoker"] = df["SMOKE100"].map({
        1: 1,
        2: 0,
    })


    # --------------------------------------------------------
    # STROKE
    # --------------------------------------------------------
    #
    # CVDSTRK3:
    # 1 = Yes
    # 2 = No
    # 7 = Don't know
    # 9 = Refused

    df["CVDSTRK3"] = df["CVDSTRK3"].replace({
        7: np.nan,
        9: np.nan,
    })

    df["Stroke"] = df["CVDSTRK3"].map({
        1: 1,
        2: 0,
    })


    # --------------------------------------------------------
    # HEART DISEASE / HEART ATTACK
    # --------------------------------------------------------
    #
    # _MICHD:
    # 1 = Yes
    # 2 = No
    # 9 = missing/unknown

    df["_MICHD"] = df["_MICHD"].replace({
        9: np.nan,
    })

    df["HeartDiseaseorAttack"] = df["_MICHD"].map({
        1: 1,
        2: 0,
    })


    # --------------------------------------------------------
    # PHYSICAL ACTIVITY
    # --------------------------------------------------------
    #
    # PA1MIN_ is the CDC-calculated total minutes of physical
    # activity per week
    #
    # 99999 represents missing/refused.

    df["PA1MIN_"] = df["PA1MIN_"].replace({
        99999: np.nan,
    })

    df["PhysActivity"] = df["PA1MIN_"]


    # --------------------------------------------------------
    # FRUIT CONSUMPTION
    # --------------------------------------------------------
    #
    # _FRUTSUM is the CDC-calculated total fruits consumed per
    # day, stored as servings * 100 (e.g. 150 -> 1.50/day).
    #
    # 9999 represents missing/refused.

    df["_FRUTSUM"] = df["_FRUTSUM"].replace({
        9999: np.nan,
    })

    df["Fruits"] = df["_FRUTSUM"] / 100.0


    # --------------------------------------------------------
    # VEGETABLE CONSUMPTION
    # --------------------------------------------------------
    #
    # _VEGESUM is the CDC-calculated total vegetables consumed
    # per day, stored as servings * 100.
    #
    # 9999 represents missing/refused.

    df["_VEGESUM"] = df["_VEGESUM"].replace({
        9999: np.nan,
    })

    df["Veggies"] = df["_VEGESUM"] / 100.0


    # --------------------------------------------------------
    # HEAVY ALCOHOL CONSUMPTION
    # --------------------------------------------------------
    #
    # _RFDRHV5:
    # 1 = No
    # 2 = Yes
    # 9 = missing
    #
    # Convert to 0/1.

    df["_RFDRHV5"] = df["_RFDRHV5"].replace({
        9: np.nan,
    })

    df["HvyAlcoholConsump"] = df["_RFDRHV5"].map({
        1: 0,
        2: 1,
    })


    # --------------------------------------------------------
    # HEALTHCARE COVERAGE
    # --------------------------------------------------------
    #
    # HLTHPLN1:
    # 1 = Yes
    # 2 = No
    # 7 = Don't know
    # 9 = Refused

    df["HLTHPLN1"] = df["HLTHPLN1"].replace({
        7: np.nan,
        9: np.nan,
    })

    df["AnyHealthcare"] = df["HLTHPLN1"].map({
        1: 1,
        2: 0,
    })


    # --------------------------------------------------------
    # COULD NOT SEE DOCTOR BECAUSE OF COST
    # --------------------------------------------------------
    #
    # MEDCOST:
    # 1 = Yes
    # 2 = No
    # 7 = Don't know
    # 9 = Refused

    df["MEDCOST"] = df["MEDCOST"].replace({
        7: np.nan,
        9: np.nan,
    })

    df["NoDocbcCost"] = df["MEDCOST"].map({
        1: 1,
        2: 0,
    })


    # --------------------------------------------------------
    # GENERAL HEALTH
    # --------------------------------------------------------
    #
    # 1 = Excellent
    # 2 = Very good
    # 3 = Good
    # 4 = Fair
    # 5 = Poor
    # 7 = Don't know
    # 9 = Refused

    df["GENHLTH"] = df["GENHLTH"].replace({
        7: np.nan,
        9: np.nan,
    })

    df["GenHlth"] = df["GENHLTH"]


    # --------------------------------------------------------
    # MENTAL HEALTH
    # --------------------------------------------------------
    #
    # 0-30 = number of days
    # 88 = none
    # 77 = don't know
    # 99 = refused
    #
    # Convert 88 to 0 because "none" means zero days.

    df["MENTHLTH"] = df["MENTHLTH"].replace({
        88: 0,
        77: np.nan,
        99: np.nan,
    })

    df["MentHlth"] = df["MENTHLTH"]


    # --------------------------------------------------------
    # PHYSICAL HEALTH
    # --------------------------------------------------------

    df["PHYSHLTH"] = df["PHYSHLTH"].replace({
        88: 0,
        77: np.nan,
        99: np.nan,
    })

    df["PhysHlth"] = df["PHYSHLTH"]


    # --------------------------------------------------------
    # DIFFICULTY WALKING
    # --------------------------------------------------------
    #
    # 1 = Yes
    # 2 = No
    # 7 = Don't know
    # 9 = Refused

    df["DIFFWALK"] = df["DIFFWALK"].replace({
        7: np.nan,
        9: np.nan,
    })

    df["DiffWalk"] = df["DIFFWALK"].map({
        1: 1,
        2: 0,
    })


    # --------------------------------------------------------
    # SEX
    # --------------------------------------------------------
    #
    # 1 = Male
    # 2 = Female
    #
    # Convert to:
    # 0 = Female
    # 1 = Male
    #
    # 7/9 are invalid/missing responses.

    df["SEX"] = df["SEX"].replace({
        7: np.nan,
        9: np.nan,
    })

    df["Sex"] = df["SEX"].map({
        1: 1,
        2: 0,
    })


    # --------------------------------------------------------
    # AGE
    # --------------------------------------------------------
    #
    # _AGE80 is the CDC-imputed single-year age (top-coded at 80+)

    df["Age"] = df["_AGE80"]


    # --------------------------------------------------------
    # EDUCATION
    # --------------------------------------------------------
    #
    # EDUCA is an ordinal category, with 1-6 category label in place.
    #
    # 9 = refused

    df["EDUCA"] = df["EDUCA"].replace({
        9: np.nan,
    })

    df["Education"] = df["EDUCA"]


    # --------------------------------------------------------
    # INCOME
    # --------------------------------------------------------
    #
    # INCOME2:
    # 1-8 = income categories
    # 77 = don't know
    # 99 = refused
    #
    # INCOME2 is an ordinal bracket, so we map it to the dollar
    # midpoint of each bracket to get a true numeric feature
    # rather than leaving the raw 1-8 category coding in place.

    df["INCOME2"] = df["INCOME2"].replace({
        77: np.nan,
        99: np.nan,
    })

    df["Income"] = df["INCOME2"].map({
        1: 5000,
        2: 12500,
        3: 17500,
        4: 22500,
        5: 30000,
        6: 42500,
        7: 62500,
        8: 100000,
    })


    # --------------------------------------------------------
    # SELECTED VARIABLES
    # --------------------------------------------------------
    #
    # Of the 21 features (excluding the target), 12 are
    # categorical (binary yes/no or ordinal codes): HighBP,
    # HighChol, CholCheck, Smoker, Stroke, HeartDiseaseorAttack,
    # HvyAlcoholConsump, AnyHealthcare, NoDocbcCost, GenHlth,
    # DiffWalk, Sex, Education.
    #
    # The remaining 9 numeric columns: BMI, MentHlth,
    # PhysHlth, Fruits (servings/day), Veggies (servings/day),
    # Income (dollar bracket midpoint),PhysActivity (minutes/week),
    # Age (single-year, top-coded at 80).

    final_columns = [
        "Diabetes_012",
        "HighBP",
        "HighChol",
        "CholCheck",
        "BMI",
        "Smoker",
        "Stroke",
        "HeartDiseaseorAttack",
        "PhysActivity",
        "Fruits",
        "Veggies",
        "HvyAlcoholConsump",
        "AnyHealthcare",
        "NoDocbcCost",
        "GenHlth",
        "MentHlth",
        "PhysHlth",
        "DiffWalk",
        "Sex",
        "Age",
        "Education",
        "Income",
    ]

    df = df[final_columns].copy()

    return df

# ============================================================
# INSPECT
# ============================================================

def inspect(df):

    print("\n======== DATASET SUMMARY ========")

    print("Number of rows:", len(df))
    print("Number of variables:", len(df.columns))

    print("\nVariables:")

    for column in df.columns:
        print("-", column)

    print("\nData types:")
    print(df.dtypes)

    print("\nFirst five rows:")
    print(df.head())

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nDuplicate rows:")
    print(df.duplicated().sum())

    duplicate_count = df.duplicated().sum()

    if duplicate_count > 0:
        print("\nSome duplicate rows:")

        print(
            df[
                df.duplicated(keep=False)
            ]
            .sort_values(list(df.columns))
            .head(10)
        )
        

# ============================================================
# CLEAN COLUMN NAMES
# ============================================================

def clean_columns(df):

    new_columns = []

    for column in df.columns:

        new_columns.append(column.lower())

    df.columns = new_columns

    return df

# ============================================================
# DROP DUPLICATES
# ============================================================
def drop_duplicates(df):
        # --------------------------------------------------------
        # REMOVE INCOMPLETE OBSERVATIONS
        # --------------------------------------------------------
    
        before_drop = len(df)
    
        #df = df.dropna().reset_index(drop=True)
        # remove duplicate rows            
        df = df.drop_duplicates().reset_index(drop=True)
    
        after_drop_duplicates = len(df)
    
        print("\nMissing-value removal:")
        print("Rows before:", before_drop)
        print("Rows after: ", after_drop_duplicates)
        print("Rows removed:", before_drop - after_drop_duplicates)
    
        return df
# ============================================================
# VALIDATE
# ============================================================

def validate(df):

    print("\n======== DATA VALIDATION ========")

    # --------------------------------------------------------
    # AGE
    # --------------------------------------------------------

    print("\nAge:")
    print("Minimum:", df["age"].min())
    print("Maximum:", df["age"].max())

    invalid_age = df[(df["age"] < 17) | (df["age"] > 81)]

    print("Invalid age values:", len(invalid_age))


    # --------------------------------------------------------
    # BMI
    # --------------------------------------------------------

    print("\nBMI:")
    print("Minimum:", df["bmi"].min())
    print("Maximum:", df["bmi"].max())

    invalid_bmi = df[
        (df["bmi"] < 0) |
        (df["bmi"] > 100)
    ]

    print("Invalid BMI values:", len(invalid_bmi))


    # --------------------------------------------------------
    # TARGET
    # --------------------------------------------------------

    print("\nDiabetes target:")
    print(df["diabetes_012"].value_counts().sort_index())


    # --------------------------------------------------------
    # CATEGORICAL / BINARY VARIABLES
    # --------------------------------------------------------

    binary_columns = [
        "highbp",
        "highchol",
        "cholcheck",
        "smoker",
        "stroke",
        "heartdiseaseorattack",
        "hvyalcoholconsump",
        "anyhealthcare",
        "nodocbccost",
        "diffwalk",
        "sex",
    ]

    print("\nBinary-variable validation:")

    for column in binary_columns:

        values = sorted(df[column].unique())

        invalid = [
            value
            for value in values
            if value not in [0, 1]
        ]

        if invalid:
            print(
                f"WARNING: {column} contains "
                f"unexpected values: {invalid}"
            )
        else:
            print(f"{column}: OK")


    # --------------------------------------------------------
    # EDUCATION
    # --------------------------------------------------------

    print("\nEducation categories:")
    print(
        sorted(
            df["education"].unique()
        )
    )


    # --------------------------------------------------------
    # INCOME
    # --------------------------------------------------------

    print("\nIncome categories:")
    print(
        sorted(
            df["income"].unique()
        )
    )


# ============================================================
# SAVE
# ============================================================

def save(df):

    print("\nSaving dataset to data folder...")

    DEFAULT_OUTDIR.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_parquet(
        OUTPUT_PATH,
        index=False
    )

    print(f"\nDataset saved to:")
    print(OUTPUT_PATH)

# ============================================================
# MAIN
# ============================================================

def main():

    # 1. Download/read official BRFSS
    df = pull()

    # 2. Inspect raw selected data
    print("\n\n======== RAW DATA ========")
    inspect(df)

    # 3. Clean and transform
    df = clean(df)

    # 4. Rename columns and drop duplicates
    df = clean_columns(df)
    df = drop_duplicates(df)

    # 5. Validate final dataset
    validate(df)

    # 6. Inspect final dataset
    print("\n\n======== FINAL DATASET ========")
    inspect(df)

    # 7. Save
    save(df)

    print("\nDone!")


if __name__ == "__main__":
    main()