import pandas as pd
import numpy as np
from tqdm import tqdm
import os

def generate_credit_risk_data(num_samples=100000, file_path=r"E:\ML\Projects\IITH\New folder\new_data.csv", set_name="data"):
    
    features = [
        'age', 'income', 'monthly_income', 'income_category', 'customer_age', 'debt_ratio',
        'revolving_utilization_rate', 'avg_utilization_ratio', 'avg_open_to_buy', 'credit_limit',
        'limit_bal', 'dependent_count', 'number_of_dependents', 'education', 'education_level',
        'marital_status', 'married_single', 'profession', 'house_ownership', 'car_ownership',
        'current_job_yrs', 'current_house_yrs', 'num_open_credit_lines', 'num_real_estate_loans',
        'num_delinq_30_59_days', 'num_delinq_60_89_days', 'num_delinq_90_plus_days', 'pay_0',
        'pay_2', 'pay_3', 'pay_4', 'pay_5', 'pay_6', 'pay_amt1', 'pay_amt2', 'pay_amt3',
        'pay_amt4', 'pay_amt5', 'pay_amt6', 'total_trans_amt', 'total_trans_ct',
        'total_amt_chng_q4_q1', 'total_ct_chng_q4_q1', 'total_relationship_count',
        'contacts_count_12_mon', 'months_on_book', 'months_inactive_12_mon', 'loan_amount',
        'loan_to_income_ratio', 'credit_history_length', 'payment_delay_days',
        'missed_payment_count', 'payment_failure_rate', 'emi_transaction_ratio',
        'bill_payment_ratio', 'transaction_frequency', 'transaction_amount_avg',
        'transaction_amount_variance', 'transaction_growth_rate', 'avg_transaction_value',
        'fraction_transactions_above_5000', 'unique_contacts_count', 'avg_message_response_time',
        'messaging_frequency', 'social_graph_density', 'peer_defaulter_count',
        'shared_location_with_peers', 'new_contact_growth_rate', 'call_duration_std_dev',
        'avg_call_duration', 'total_call_count', 'total_sms_count', 'recharge_frequency',
        'avg_recharge_amount', 'mobile_data_usage', 'device_type', 'device_age',
        'device_security_score', 'rooted_jailbroken_flag', 'os_version_age', 'sim_swap_flag',
        'device_change_flag', 'login_frequency', 'login_time_anomaly_score',
        'session_duration_avg', 'session_duration_outliers', 'unusual_app_uninstalls',
        'network_connection_count', 'banking_app_sessions', 'inter_session_time',
        'fintech_apps_count', 'home_location_consistency', 'work_location_consistency',
        'avg_daily_travel_distance', 'max_radius_from_home', 'unique_locations_per_week',
        'geolocation_entropy', 'geolocation_change_frequency', 'night_time_movement_ratio',
        'commute_regularity_score', 'social_network_risk_score', 'urbanization_index',
        'local_unemployment_rate', 'pincode_default_rate', 'state_upi_penetration_rate',
        'macroeconomic_trend_index', 'financial_news_mention_count', 'job_posting_count',
        'industry_risk_score', 'sentiment_score', 'location_stability', 'payment_regularity',
        'account_age', 'transaction_category_diversity', 'fraud_alert_history',
        'ip_address_velocity', 'bankruptcy_flag', 'credit_inquiry_count', 'risk_flag',
        'probability_of_default'
    ]
    
    data = {}
    
    progress_desc = f"Generating {set_name.capitalize()} Set"
    with tqdm(total=len(features), desc=progress_desc, unit="feature") as pbar:

        def update_progress(feature_name, value):
            data[feature_name] = value
            pbar.update(1)

        value = np.random.randint(21, 70, num_samples)
        update_progress('age', value)
        
        value = np.random.lognormal(mean=11.5, sigma=0.7, size=num_samples)
        update_progress('income', value)
        
        value = data['income'] / 12
        update_progress('monthly_income', value)
        
        bins = [0, 40000, 80000, 120000, np.inf]
        labels = ['Low', 'Medium', 'High', 'Very High']
        value = pd.cut(data['income'], bins=bins, labels=labels, right=False).astype(str)
        update_progress('income_category', value)
        
        value = data['age']
        update_progress('customer_age', value)
        
        value = np.random.beta(a=2, b=5, size=num_samples) * 2.5
        update_progress('debt_ratio', value)
        
        value = np.random.beta(a=2, b=3, size=num_samples)
        update_progress('revolving_utilization_rate', value)
        
        value = data['revolving_utilization_rate'] * np.random.uniform(0.95, 1.05, num_samples)
        update_progress('avg_utilization_ratio', value)
        
        credit_limit_options = [5000, 10000, 15000, 20000, 25000, 50000, 75000, 100000]
        value = np.random.choice(credit_limit_options, num_samples) + np.random.randint(0, 5000, num_samples)
        update_progress('credit_limit', value)
        
        value = data['credit_limit'] * data['revolving_utilization_rate']
        update_progress('limit_bal', value)
        
        value = (data['credit_limit'] - data['limit_bal'])
        update_progress('avg_open_to_buy', value)
        
        value = np.random.choice([0, 1, 2, 3, 4, 5], num_samples, p=[0.3, 0.3, 0.2, 0.1, 0.05, 0.05])
        update_progress('dependent_count', value)
        
        value = data['dependent_count']
        update_progress('number_of_dependents', value)
        
        edu_options = ['High School', 'Graduate', 'Post-Graduate', 'Doctorate', 'Uneducated']
        value = np.random.choice(edu_options, num_samples, p=[0.3, 0.4, 0.2, 0.05, 0.05])
        update_progress('education', value)
        
        value = data['education']
        update_progress('education_level', value)
        
        value = np.random.choice(['Married', 'Single', 'Divorced'], num_samples, p=[0.6, 0.3, 0.1])
        update_progress('marital_status', value)
        
        value = (data['marital_status'] == 'Single').astype(int)
        update_progress('married_single', value)
        
        prof_options = ['Salaried', 'Business', 'Self-Employed', 'Student', 'Unemployed']
        value = np.random.choice(prof_options, num_samples, p=[0.5, 0.2, 0.2, 0.05, 0.05])
        update_progress('profession', value)
        
        value = np.random.choice(['Rented', 'Owned', 'Mortgaged'], num_samples, p=[0.5, 0.4, 0.1])
        update_progress('house_ownership', value)

        value = np.random.choice([0, 1], num_samples, p=[0.4, 0.6])
        update_progress('car_ownership', value)
        
        value = np.random.randint(0, 30, num_samples)
        update_progress('current_job_yrs', value)
        
        value = np.random.randint(0, 30, num_samples)
        update_progress('current_house_yrs', value)
        
        value = np.random.poisson(10, num_samples)
        update_progress('num_open_credit_lines', value)
        
        value = np.random.poisson(1, num_samples)
        update_progress('num_real_estate_loans', value)
        
        value = np.random.poisson(0.1, num_samples)
        update_progress('num_delinq_30_59_days', value)
        
        value = np.random.poisson(0.05, num_samples)
        update_progress('num_delinq_60_89_days', value)
        
        value = np.random.poisson(0.02, num_samples)
        update_progress('num_delinq_90_plus_days', value)
        
        for i in [0, 2, 3, 4, 5, 6]:
            value = np.random.poisson(0.2, num_samples)
            update_progress(f'pay_{i}', value)
            
        for i in range(1, 7):
            value = np.random.lognormal(mean=8, sigma=1.5, size=num_samples)
            update_progress(f'pay_amt{i}', value)
            
        value = np.random.lognormal(mean=8, sigma=1.0, size=num_samples) * 12
        update_progress('total_trans_amt', value)
        
        value = np.random.poisson(80, num_samples)
        update_progress('total_trans_ct', value)
        
        value = np.random.uniform(0.4, 1.6, num_samples)
        update_progress('total_amt_chng_q4_q1', value)
        
        value = np.random.uniform(0.5, 1.5, num_samples)
        update_progress('total_ct_chng_q4_q1', value)
        
        value = np.random.randint(1, 7, num_samples)
        update_progress('total_relationship_count', value)
        
        value = np.random.poisson(2, num_samples)
        update_progress('contacts_count_12_mon', value)
        
        value = np.random.randint(12, 60, num_samples)
        update_progress('months_on_book', value)
        
        value = np.random.poisson(1.5, num_samples)
        update_progress('months_inactive_12_mon', value)
        
        value = np.random.lognormal(mean=12, sigma=1.0, size=num_samples)
        update_progress('loan_amount', value)
        
        value = data['loan_amount'] / (data['income'] + 1e-6)
        update_progress('loan_to_income_ratio', value)
        
        value = data['months_on_book']
        update_progress('credit_history_length', value)
        
        value = np.random.poisson(5, num_samples)
        update_progress('payment_delay_days', value)
        
        value = np.random.poisson(0.5, num_samples)
        update_progress('missed_payment_count', value)
        
        value = np.random.beta(a=0.5, b=10, size=num_samples)
        update_progress('payment_failure_rate', value)
        
        value = np.random.uniform(0, 0.5, num_samples)
        update_progress('emi_transaction_ratio', value)
        
        value = np.random.uniform(0.5, 1.0, num_samples)
        update_progress('bill_payment_ratio', value)
        
        value = np.random.uniform(1, 30, num_samples)
        update_progress('transaction_frequency', value)
        
        value = data['total_trans_amt'] / (data['total_trans_ct'] + 1)
        update_progress('transaction_amount_avg', value)
        
        value = np.random.lognormal(mean=10, sigma=2.0, size=num_samples)
        update_progress('transaction_amount_variance', value)
        
        value = np.random.normal(0.05, 0.1, num_samples)
        update_progress('transaction_growth_rate', value)
        
        value = data['transaction_amount_avg']
        update_progress('avg_transaction_value', value)
        
        value = np.random.beta(a=0.1, b=5, size=num_samples)
        update_progress('fraction_transactions_above_5000', value)
        
        value = np.random.poisson(50, num_samples)
        update_progress('unique_contacts_count', value)
        
        value = np.random.lognormal(mean=5, sigma=1.0, size=num_samples)
        update_progress('avg_message_response_time', value)
        
        value = np.random.uniform(0, 50, num_samples)
        update_progress('messaging_frequency', value)
        
        value = np.random.beta(a=2, b=8, size=num_samples)
        update_progress('social_graph_density', value)
        
        value = np.random.poisson(0.2, num_samples)
        update_progress('peer_defaulter_count', value)
        
        value = np.random.beta(a=2, b=5, size=num_samples)
        update_progress('shared_location_with_peers', value)
        
        value = np.random.normal(0.1, 0.2, num_samples)
        update_progress('new_contact_growth_rate', value)
        
        value = np.random.lognormal(mean=3, sigma=0.5, size=num_samples)
        update_progress('call_duration_std_dev', value)
        
        value = np.random.lognormal(mean=4, sigma=0.8, size=num_samples)
        update_progress('avg_call_duration', value)
        
        value = np.random.poisson(150, num_samples)
        update_progress('total_call_count', value)
        
        value = np.random.poisson(200, num_samples)
        update_progress('total_sms_count', value)
        
        value = np.random.uniform(1, 10, num_samples)
        update_progress('recharge_frequency', value)
        
        value = np.random.choice([100, 200, 300, 500], num_samples)
        update_progress('avg_recharge_amount', value)
        
        value = np.random.lognormal(mean=9, sigma=0.5, size=num_samples)
        update_progress('mobile_data_usage', value)
        
        value = np.random.choice(['Android', 'iOS', 'Other'], num_samples, p=[0.8, 0.19, 0.01])
        update_progress('device_type', value)
        
        value = np.random.randint(0, 5, num_samples)
        update_progress('device_age', value)
        
        value = np.random.uniform(0, 1, num_samples)
        update_progress('device_security_score', value)
        
        value = np.random.choice([0, 1], num_samples, p=[0.95, 0.05])
        update_progress('rooted_jailbroken_flag', value)
        
        value = np.random.randint(0, 4, num_samples)
        update_progress('os_version_age', value)
        
        value = np.random.choice([0, 1], num_samples, p=[0.98, 0.02])
        update_progress('sim_swap_flag', value)
        
        value = np.random.choice([0, 1], num_samples, p=[0.9, 0.1])
        update_progress('device_change_flag', value)
        
        value = np.random.uniform(1, 20, num_samples)
        update_progress('login_frequency', value)
        
        value = np.random.beta(a=0.5, b=5, size=num_samples)
        update_progress('login_time_anomaly_score', value)
        
        value = np.random.lognormal(mean=5, sigma=0.6, size=num_samples)
        update_progress('session_duration_avg', value)
        
        value = np.random.poisson(0.1, num_samples)
        update_progress('session_duration_outliers', value)
        
        value = np.random.poisson(1, num_samples)
        update_progress('unusual_app_uninstalls', value)
        
        value = np.random.poisson(5, num_samples)
        update_progress('network_connection_count', value)
        
        value = np.random.poisson(10, num_samples)
        update_progress('banking_app_sessions', value)
        
        value = np.random.lognormal(mean=10, sigma=1.0, size=num_samples)
        update_progress('inter_session_time', value)
        
        value = np.random.poisson(3, num_samples)
        update_progress('fintech_apps_count', value)
        
        value = np.random.beta(a=8, b=2, size=num_samples)
        update_progress('home_location_consistency', value)
        
        value = np.random.beta(a=7, b=3, size=num_samples)
        update_progress('work_location_consistency', value)
        
        value = np.random.lognormal(mean=2, sigma=0.8, size=num_samples)
        update_progress('avg_daily_travel_distance', value)
        
        value = data['avg_daily_travel_distance'] * np.random.uniform(2, 5, num_samples)
        update_progress('max_radius_from_home', value)
        
        value = np.random.poisson(5, num_samples)
        update_progress('unique_locations_per_week', value)
        
        value = np.random.uniform(0, 5, num_samples)
        update_progress('geolocation_entropy', value)
        
        value = np.random.uniform(0, 0.2, num_samples)
        update_progress('geolocation_change_frequency', value)
        
        value = np.random.beta(a=2, b=8, size=num_samples)
        update_progress('night_time_movement_ratio', value)
        
        value = np.random.beta(a=7, b=3, size=num_samples)
        update_progress('commute_regularity_score', value)
        
        value = np.random.beta(a=2, b=5, size=num_samples)
        update_progress('social_network_risk_score', value)
        
        value = np.random.uniform(0, 1, num_samples)
        update_progress('urbanization_index', value)
        
        value = np.random.uniform(0.02, 0.15, num_samples)
        update_progress('local_unemployment_rate', value)
        
        value = np.random.beta(a=2, b=5, size=num_samples)
        update_progress('pincode_default_rate', value)
        
        value = np.random.uniform(0.1, 0.8, num_samples)
        update_progress('state_upi_penetration_rate', value)
        
        value = np.random.normal(100, 10, num_samples)
        update_progress('macroeconomic_trend_index', value)
        
        value = np.random.poisson(1, num_samples)
        update_progress('financial_news_mention_count', value)
        
        value = np.random.poisson(5, num_samples)
        update_progress('job_posting_count', value)
        
        value = np.random.uniform(0, 1, num_samples)
        update_progress('industry_risk_score', value)
        
        value = np.random.normal(0, 0.2, num_samples)
        update_progress('sentiment_score', value)
        
        value = data['home_location_consistency']
        update_progress('location_stability', value)
        
        value = np.random.beta(a=8, b=2, size=num_samples)
        update_progress('payment_regularity', value)
        
        value = data['months_on_book']
        update_progress('account_age', value)
        
        value = np.random.poisson(4, num_samples)
        update_progress('transaction_category_diversity', value)
        
        value = np.random.choice([0, 1], num_samples, p=[0.98, 0.02])
        update_progress('fraud_alert_history', value)
        
        value = np.random.poisson(2, num_samples)
        update_progress('ip_address_velocity', value)
        
        value = np.random.choice([0, 1], num_samples, p=[0.99, 0.01])
        update_progress('bankruptcy_flag', value)
        
        value = np.random.poisson(1, num_samples)
        update_progress('credit_inquiry_count', value)
        
        base_score = -2.5
        base_score += data['debt_ratio'] * 1.5
        base_score += data['revolving_utilization_rate'] * 1.0
        base_score -= (data['income'] / 100000) * 0.5
        base_score += data['num_delinq_90_plus_days'] * 2.0
        base_score += data['num_delinq_60_89_days'] * 1.0
        base_score += data['num_delinq_30_59_days'] * 0.5
        base_score -= (data['months_on_book'] / 12) * 0.2
        base_score += data['months_inactive_12_mon'] * 0.1
        base_score += data['bankruptcy_flag'] * 3.0
        base_score += data['credit_inquiry_count'] * 0.1
        base_score -= data['device_security_score'] * 0.5
        base_score += data['pincode_default_rate'] * 1.0
        base_score -= data['payment_regularity'] * 1.0
        base_score += np.random.normal(0, 0.5, num_samples)
        
        value = 1 / (1 + np.exp(-base_score))
        update_progress('probability_of_default', value)
        
        default_threshold = np.random.normal(0.15, 0.05, num_samples)
        value = (data['probability_of_default'] > default_threshold).astype(int)
        update_progress('risk_flag', value)

    df = pd.DataFrame(data)
    df = df[features]
    
    try:
        output_dir = os.path.dirname(file_path)
        if output_dir and not os.path.exists(output_dir):
            print(f"Creating directory: {output_dir}")
            os.makedirs(output_dir)
            
        print(f"\nSaving {num_samples} records to {file_path}...")
        df.to_csv(file_path, index=False)
        print(f"{set_name.capitalize()} set generated and saved successfully.")
        
    except Exception as e:
        print(f"\nAn error occurred while saving the file: {e}")
        print("Please check the file path and permissions.")

if __name__ == '__main__':
    base_path = r"E:\ML\Projects\IITH\New folder"
    
    # Define the number of records for each dataset
    dataset_sizes = {
        'train': 2000000,
        'validation': 15000,
        'test': 15000
    }
    
    # Generate each dataset
    for set_name, num_records in dataset_sizes.items():
        output_file_path = os.path.join(base_path, f"{set_name}_data.csv")
        print("-" * 50)
        generate_credit_risk_data(num_samples=num_records, file_path=output_file_path, set_name=set_name)
    
    print("-" * 50)
    print("\nAll datasets (train, validation, test) have been generated.")

