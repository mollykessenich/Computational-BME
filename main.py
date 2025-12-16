import csv
import warnings
import matplotlib.pyplot as plt
import statistics
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

class Patient: 

    all_patients = []
    death_age = []
    education_lvl = {}

    def __init__(self, DonorID, ABeta40: float , ABeta42: float, tTau: float, pTau: float):
        self.DonorID = DonorID
        self.ABeta40 = ABeta40
        self.ABeta42 = ABeta42
        self.tTau = tTau
        self.pTau = pTau
        self.sex = None
        self.death_age = None
        self.ed_lvl = None
        self.cog_stat = None
        self.age_symp_on = None
        self.age_diag = None 
        self.head_inj = None
        self.thal_score = None
        self.atherosclerosis = None
        # Add normalized values as attributes
        self.ABeta40_zscore = None
        self.ABeta42_zscore = None
        Patient.all_patients.append(self)

    def __repr__(self):
        return f"{self.DonorID} | sex: {self.sex} | ABeta40 {self.ABeta40} (z: {self.ABeta40_zscore:.3f}) | ABeta42 {self.ABeta42} (z: {self.ABeta42_zscore:.3f}) | tTau {self.tTau} | pTau {self.pTau} | Death Age {self.death_age} | Thal Score {self.thal_score} | Atherosclerosis {self.atherosclerosis}"

    def get_id(self):
        return self.DonorID

    def get_ABeta42(self):
        return self.ABeta42
    
    def get_thal(self):
        return self.thal_score
    
    def get_death_age(self):
        return self.death_age

    @classmethod
    def normalize_biomarkers(cls):
        """
        Apply Z-score normalization to ABeta40 and ABeta42 biomarkers.
        For each biomarker, subtract the mean and divide by the standard deviation.
        """
        # Calculate means and standard deviations
        abeta40_values = [patient.ABeta40 for patient in cls.all_patients]
        abeta42_values = [patient.ABeta42 for patient in cls.all_patients]
        
        mean_abeta40 = statistics.mean(abeta40_values)
        stdev_abeta40 = statistics.stdev(abeta40_values)
        
        mean_abeta42 = statistics.mean(abeta42_values)
        stdev_abeta42 = statistics.stdev(abeta42_values)
        
        print(f"ABeta40: mean = {mean_abeta40:.3f}, std = {stdev_abeta40:.3f}")
        print(f"ABeta42: mean = {mean_abeta42:.3f}, std = {stdev_abeta42:.3f}")
        
        # Apply Z-score normalization to each patient
        for patient in cls.all_patients:
            patient.ABeta40_zscore = (patient.ABeta40 - mean_abeta40) / stdev_abeta40
            patient.ABeta42_zscore = (patient.ABeta42 - mean_abeta42) / stdev_abeta42

    @classmethod
    def combine_data(cls, filename: str):
        with open(filename, encoding="utf8") as f:
            reader = csv.DictReader(f)
            rows_of_patients = list(reader)
            for row in range(len(rows_of_patients)):
                if Patient.all_patients[row].DonorID == rows_of_patients[row]["Donor ID"]:
                    if rows_of_patients[row]["Sex"] != "":
                        Patient.all_patients[row].sex = rows_of_patients[row]["Sex"]

                    if rows_of_patients[row]["Age at Death"] != "":
                        Patient.all_patients[row].death_age = int(rows_of_patients[row]["Age at Death"])

                    if rows_of_patients[row]["Highest level of education"] != "":
                        Patient.all_patients[row].ed_lvl = rows_of_patients[row]["Highest level of education"]

                    if rows_of_patients[row]["Cognitive Status"] != "":
                        Patient.all_patients[row].cog_stat = rows_of_patients[row]["Cognitive Status"]

                    if rows_of_patients[row]["Age of onset cognitive symptoms"] != "":
                        Patient.all_patients[row].age_symp_on = int(rows_of_patients[row]["Age of onset cognitive symptoms"])

                    if rows_of_patients[row]["Age of Dementia diagnosis"] != "":
                        Patient.all_patients[row].age_diag = int(rows_of_patients[row]["Age of Dementia diagnosis"])

                    if rows_of_patients[row]["Known head injury"] != "":
                        Patient.all_patients[row].head_inj = rows_of_patients[row]["Known head injury"]

                    if rows_of_patients[row]["Thal"] != "":
                        Patient.all_patients[row].thal_score = int(rows_of_patients[row]["Thal"].split()[1])
                    
                    # atherosclerosis part
                    if rows_of_patients[row]["Atherosclerosis"] != "":
                        Patient.all_patients[row].atherosclerosis = rows_of_patients[row]["Atherosclerosis"]
        
                else:
                    warnings.warn("IDs do not match.")

    @classmethod
    def instantiate_from_csv(cls, filename: str, other_file: str):
        #open csv and create list of all rows
        with open(filename, encoding="utf8") as f:
            reader = csv.DictReader(f)
            rows_of_patients = list(reader)
            #for line in csv create object
            for row in rows_of_patients:
                Patient(
                    DonorID = row['Donor ID'],
                    ABeta40 = float(row['ABeta40 pg/ug']),
                    ABeta42 = float(row['ABeta42 pg/ug']),
                    tTau = float(row['tTAU pg/ug']),
                    pTau = float(row['pTAU pg/ug'])
                )
            Patient.all_patients.sort(key = Patient.get_id)
            Patient.combine_data(other_file)

#to plot astherosclerosis
    @classmethod
    def plot_atherosclerosis_beta(cls):
        athero_groups = {}

        for patient in cls.all_patients:
            if patient.atherosclerosis is not None and patient.atherosclerosis != "":
                if patient.atherosclerosis not in athero_groups:
                    athero_groups[patient.atherosclerosis] = []
                # Calculate normalized average of ABeta40 and ABeta42
                normalized_avg = (patient.ABeta40_zscore + patient.ABeta42_zscore) / 2
                athero_groups[patient.atherosclerosis].append(normalized_avg)

        print("Normalized Average ABeta (ABeta40 + ABeta42)/2:", athero_groups)

        categories = list(athero_groups.keys())
        normalized_avg_data = [athero_groups[cat] for cat in categories]
    
        plt.figure(figsize=(8, 6))
        plt.boxplot(normalized_avg_data, tick_labels=categories)
        plt.xlabel("Atherosclerosis Status")
        plt.ylabel("Normalized Average ABeta (Z-score)")
        plt.title("Normalized Average ABeta Levels by Atherosclerosis Status")
        plt.show()


    #  one-way ANOVA Test
    @classmethod
    def _athero_label(cls, raw):
        """Normalize atherosclerosis labels to a consistent set."""
        if raw is None:
            return None
        s = str(raw).strip().lower()
        if s in {"none", "no", "0"}:
            return "None"
        if s in {"mild", "1"}:
            return "Mild"
        if s in {"moderate", "2"}:
            return "Moderate"
        if s in {"severe", "severe atherosclerosis", "3"}:
            return "Severe"
        # fallback: keep whatever text but make it pretty
        return s.title()

    @classmethod
    def _group_normalized_abeta_avg_by_athero(cls):
        """
        Build {category: [ (Aβ40_z + Aβ42_z)/2, ... ]} and return (ordered_categories, groups).
        """
        groups = {}
        for p in cls.all_patients:
            if p.atherosclerosis and p.ABeta40_zscore is not None and p.ABeta42_zscore is not None:
                cat = cls._athero_label(p.atherosclerosis)
                if not cat:
                    continue
                norm_avg = (p.ABeta40_zscore + p.ABeta42_zscore) / 2
                groups.setdefault(cat, []).append(norm_avg)

        # keep a logical order if these exist, then append anything else
        ordered = [c for c in ["None", "Mild", "Moderate", "Severe"] if c in groups]
        extras = sorted([c for c in groups.keys() if c not in ordered])
        ordered.extend(extras)
        return ordered, groups



    @classmethod
    def anova_atherosclerosis_beta(cls):
        """
        One-way ANOVA on normalized avg Aβ across atherosclerosis categories.
        Prints F, p, dfs, eta^2; optionally runs Tukey HSD if statsmodels is available.
        """
        categories, groups = cls._group_normalized_abeta_avg_by_athero()
        samples = [groups[c] for c in categories]

        ns = [len(s) for s in samples]

        print("\n" + "="*60)
        print("ONE-WAY ANOVA: Normalized Avg Aβ by Atherosclerosis Category")
        print("="*60)
        for c, n in zip(categories, ns):
            if n > 1:
                mean = statistics.mean(groups[c])
                sd = statistics.stdev(groups[c])
                print(f"{c:>9}: n={n:>3} | mean={mean:>7.3f} | sd={sd:>7.3f}")
            elif n == 1:
                print(f"{c:>9}: n=  1 | mean={groups[c][0]:>7.3f} | sd=   N/A")
            else:
                print(f"{c:>9}: n=  0")

        # need ≥2 non-empty groups
        nonempty = [s for s in samples if len(s) > 0]
        if len(nonempty) < 2:
            print("\nNot enough non-empty groups to run ANOVA.")
            return

        # One-way ANOVA
        F, p = stats.f_oneway(*nonempty)

        # degrees of freedom
        k_eff = len(nonempty)
        df_between = k_eff - 1
        df_within = sum(len(s) for s in nonempty) - k_eff

        # effect size (eta^2)
        overall = [x for s in nonempty for x in s]
        grand_mean = statistics.mean(overall)
        ss_between = sum(len(s) * (statistics.mean(s) - grand_mean) ** 2 for s in nonempty)
        ss_within = sum(sum((x - statistics.mean(s)) ** 2 for x in s) for s in nonempty)
        ss_total = ss_between + ss_within
        eta_sq = ss_between / ss_total if ss_total > 0 else float('nan')

        print("\n--- ANOVA ---")
        print(f"F({df_between}, {df_within}) = {F:.4f},  p = {p:.6f}")
        print(f"Effect size (eta^2) = {eta_sq:.4f}")
        if p > 0.05:
            print("Result: FAILS to reject the null hypothesis.")
            print("There is NO statistically significant difference between groups.")
            
        else:
            print("Result: REJECTS the null hypothesis.")
            print("There IS a statistically significant difference between groups.")
            # Optional: Tukey HSD post-hoc test if statsmodels is available
            try:
                from statsmodels.stats.multicomp import pairwise_tukeyhsd
                import numpy as np

                # Prepare data for Tukey HSD
                data = []
                labels = []
                for c in categories:
                    data.extend(groups[c])
                    labels.extend([c] * len(groups[c]))

                tukey = pairwise_tukeyhsd(endog=np.array(data), groups=np.array(labels), alpha=0.05)
                print("\nTukey HSD post-hoc test results:")
                print(tukey)
            except ImportError:
                print("\nStatsmodels not available; skipping Tukey HSD post-hoc test.")
        
    @classmethod
    def _group_normalized_tau_avg_by_athero(cls):
        """
        Build {category: [ (tTau_z + pTau_z)/2, ... ]} and return (ordered_categories, groups).
        """
        groups = {}
        # Calculate mean and stdev for tTau and pTau
        tTau_values = [p.tTau for p in cls.all_patients]
        pTau_values = [p.pTau for p in cls.all_patients]
        if not tTau_values or not pTau_values:
            return [], {}
        mean_tTau = statistics.mean(tTau_values)
        stdev_tTau = statistics.stdev(tTau_values)
        mean_pTau = statistics.mean(pTau_values)
        stdev_pTau = statistics.stdev(pTau_values)
        for p in cls.all_patients:
            if p.atherosclerosis and p.tTau is not None and p.pTau is not None:
                cat = cls._athero_label(p.atherosclerosis)
                if not cat:
                    continue
                tTau_z = (p.tTau - mean_tTau) / stdev_tTau if stdev_tTau > 0 else 0
                pTau_z = (p.pTau - mean_pTau) / stdev_pTau if stdev_pTau > 0 else 0
                norm_avg = (tTau_z + pTau_z) / 2
                groups.setdefault(cat, []).append(norm_avg)
        ordered = [c for c in ["None", "Mild", "Moderate", "Severe"] if c in groups]
        extras = sorted([c for c in groups.keys() if c not in ordered])
        ordered.extend(extras)
        return ordered, groups

    @classmethod
    def anova_tau(cls):
        """
        One-way ANOVA on normalized avg Tau across atherosclerosis categories.
        Prints F, p, dfs, eta^2; optionally runs Tukey HSD if statsmodels is available.
        """
        categories, groups = cls._group_normalized_tau_avg_by_athero()
        samples = [groups[c] for c in categories]

        ns = [len(s) for s in samples]

        print("\n" + "="*60)
        print("ONE-WAY ANOVA: Normalized Avg Tau by Atherosclerosis Category")
        print("="*60)
        for c, n in zip(categories, ns):
            if n > 1:
                mean = statistics.mean(groups[c])
                sd = statistics.stdev(groups[c])
                print(f"{c:>9}: n={n:>3} | mean={mean:>7.3f} | sd={sd:>7.3f}")
            elif n == 1:
                print(f"{c:>9}: n=  1 | mean={groups[c][0]:>7.3f} | sd=   N/A")
            else:
                print(f"{c:>9}: n=  0")

        # need ≥2 non-empty groups
        nonempty = [s for s in samples if len(s) > 0]
        if len(nonempty) < 2:
            print("\nNot enough non-empty groups to run ANOVA.")
            return

        # One-way ANOVA
        F, p = stats.f_oneway(*nonempty)

        # degrees of freedom
        k_eff = len(nonempty)
        df_between = k_eff - 1
        df_within = sum(len(s) for s in nonempty) - k_eff

        # effect size (eta^2)
        overall = [x for s in nonempty for x in s]
        grand_mean = statistics.mean(overall)
        ss_between = sum(len(s) * (statistics.mean(s) - grand_mean) ** 2 for s in nonempty)
        ss_within = sum(sum((x - statistics.mean(s)) ** 2 for x in s) for s in nonempty)
        ss_total = ss_between + ss_within
        eta_sq = ss_between / ss_total if ss_total > 0 else float('nan')

        print("\n--- ANOVA ---")
        print(f"F({df_between}, {df_within}) = {F:.4f},  p = {p:.6f}")
        print(f"Effect size (eta^2) = {eta_sq:.4f}")
        
        if p > 0.05:
            print("Result: FAILS to reject the null hypothesis.")
            print("There is NO statistically significant difference between groups.")
        else:
            print("Result: REJECTS the null hypothesis.")
            print("There IS a statistically significant difference between groups.")
            # Optional: Tukey HSD post-hoc test if statsmodels is available
            try:
                from statsmodels.stats.multicomp import pairwise_tukeyhsd
                import numpy as np

                # Prepare data for Tukey HSD
                data = []
                labels = []
                for c in categories:
                    data.extend(groups[c])
                    labels.extend([c] * len(groups[c]))

                tukey = pairwise_tukeyhsd(endog=np.array(data), groups=np.array(labels), alpha=0.05)
                print("\nTukey HSD post-hoc test results:")
                print(tukey)
            except ImportError:
                print("\nStatsmodels not available; skipping Tukey HSD post-hoc test.")



# Main execution
if __name__ == "__main__":
    # Load data
    Patient.instantiate_from_csv('UpdatedLuminex.csv', 'UpdatedMetaData.csv')

    # Apply Z-score normalization
    Patient.normalize_biomarkers()

    #calling ANOVA test
    Patient.anova_atherosclerosis_beta()
    Patient.anova_tau()
    print("\n")

    # Print patients (optional)
    for patient in Patient.all_patients:
        print(patient)

    # Sort patients by ABeta42 (optional)
    # Patient.all_patients.sort(key=Patient.get_ABeta42, reverse=False)

    for patient in Patient.all_patients:
        print(patient)

    # Create atherosclerosis vs tau box plot

    # Patient.plot_atherosclerosis_beta()


#scatterplotting
    ABeta42 = []
    ABeta40 = []
    ABeta_norm = []
    Ttau = []
    Ptau = []
    tau_norm = []
    
    # Collect all biomarker values
    for patient in Patient.all_patients:
        ABeta42.append(patient.ABeta42)
        ABeta40.append(patient.ABeta40)
        Ttau.append(patient.tTau)
        Ptau.append(patient.pTau)
    
    # Calculate means and standard deviations for all biomarkers
    mean_ABeta40 = statistics.mean(ABeta40)
    mean_ABeta42 = statistics.mean(ABeta42)
    mean_Ttau = statistics.mean(Ttau)
    mean_Ptau = statistics.mean(Ptau)
    
    stdev_ABeta40 = statistics.stdev(ABeta40)
    stdev_ABeta42 = statistics.stdev(ABeta42)
    stdev_Ttau = statistics.stdev(Ttau)
    stdev_Ptau = statistics.stdev(Ptau)
    
    # Normalize each biomarker and create combined normalized values
    for patient in Patient.all_patients:
        ABeta40_zscore = (patient.ABeta40 - mean_ABeta40) / stdev_ABeta40
        ABeta42_zscore = (patient.ABeta42 - mean_ABeta42) / stdev_ABeta42
        Ttau_zscore = (patient.tTau - mean_Ttau) / stdev_Ttau
        Ptau_zscore = (patient.pTau - mean_Ptau) / stdev_Ptau
        
        ABeta_combined = (ABeta40_zscore + ABeta42_zscore) / 2
        Tau_combined = (Ttau_zscore + Ptau_zscore) / 2
        
        ABeta_norm.append(ABeta_combined)
        tau_norm.append(Tau_combined)
    


    #export to csv file
    import pandas as pd
    print(ABeta_norm)
    print(tau_norm)
    # Create a DataFrame
    df = pd.DataFrame({
    'tau': tau_norm,
    'ABeta': ABeta_norm
    })
    # Write to CSV
    df.to_csv('patient_data.csv', index=False)
    print("CSV file 'patient_data.csv' has been created.")

    df = pd.read_csv("patient_data.csv")
    x = df["tau"].values.reshape(-1, 1)
    y = df["ABeta"].values    

    model = LinearRegression()
    model.fit(x, y)
    slope = model.coef_[0]
    intercept = model.intercept_
    r2 = model.score(x, y)


    # making the scatterplot
    plt.scatter(x, y, color='blue')
    plt.plot(x, model.predict(x), color="red")
    # Annotate equation
    equation = f"y = {slope:.2f}x + {intercept:.2f}\nR² = {r2:.2f}"
    plt.text(x.min(), y.max(), equation, color="red", fontsize=12, verticalalignment='top')
    # Annotate scatterplot with labels and title
    plt.xlabel("normalized tau")
    plt.ylabel("normalized ABeta")
    plt.title("Tau vs. ABeta")
    plt.show()