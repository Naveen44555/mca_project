
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler
from sklearn.cluster import KMeans
import folium
from folium.plugins import HeatMap
import random

class ClimateRiskAnalysis:
    def init(self):
        self.data = None
        self.risk_scores = None
        self.vulnerability_clusters = None

    def load_data(self, filepath=None):
        """
        Load climate and socioeconomic data or generate sample data if filepath is None
        """
        if filepath:
            self.data = pd.read_csv(filepath)
        else:
            # Generate sample data for demonstration
            regions = [f"Region_{i}" for i in range(1, 101)]

            # Climate indicators
            temp_increase = np.random.normal(2.1, 0.8, 100)  # Mean global warming of 2.1°C with variation
            rainfall_change = np.random.normal(-5, 15, 100)  # % change in rainfall
            sea_level_rise = np.random.gamma(2, 1.5, 100)  # meters, higher in coastal areas
            extreme_events = np.random.poisson(3, 100)  # count of projected extreme events per year

            # Socioeconomic indicators
            population = np.random.lognormal(12, 1, 100)  # people in thousands
            gdp_per_capita = np.random.lognormal(9, 1, 100)  # USD
            infrastructure_quality = np.random.uniform(1, 10, 100)  # scale 1-10
            healthcare_access = np.random.uniform(20, 95, 100)  # % of population

            # Geographical data
            coastal = np.random.choice([0, 1], size=100, p=[0.7, 0.3])  # binary indicator for coastal regions
            elevation = np.random.exponential(200, 100)  # meters above sea level
            # Random coordinates for visualization (simplified)
            latitude = np.random.uniform(25, 45, 100)
            longitude = np.random.uniform(-120, -70, 100)

            self.data = pd.DataFrame({
                'region': regions,
                'temperature_increase': temp_increase,
                'rainfall_change': rainfall_change,
                'sea_level_rise': sea_level_rise,
                'extreme_events': extreme_events,
                'population': population,
                'gdp_per_capita': gdp_per_capita,
                'infrastructure_quality': infrastructure_quality,
                'healthcare_access': healthcare_access,
                'coastal': coastal,
                'elevation': elevation,
                'latitude': latitude,
                'longitude': longitude
            })

    def calculate_risk_scores(self):
        """
        Calculate climate risk scores based on hazard, exposure, and vulnerability
        """
        # Normalize indicators
        scaler = MinMaxScaler()
        climate_indicators = ['temperature_increase', 'rainfall_change', 'sea_level_rise', 'extreme_events']
        socio_indicators = ['population', 'gdp_per_capita', 'infrastructure_quality', 'healthcare_access']

        # Create copies to avoid SettingWithCopyWarning
        climate_data = scaler.fit_transform(self.data[climate_indicators])

        # Inverse the scale for gdp, infrastructure, and healthcare since higher values mean lower vulnerability
        socio_data = self.data[socio_indicators].copy()
        socio_data['gdp_per_capita'] = 1 / (socio_data['gdp_per_capita'] + 1)  # Add 1 to avoid division by zero
        socio_data['infrastructure_quality'] = (11 - socio_data['infrastructure_quality']) / 10
        socio_data['healthcare_access'] = (100 - socio_data['healthcare_access']) / 100
        socio_data = scaler.fit_transform(socio_data)

        # Calculate hazard score (climate factors)
        hazard_score = np.mean(climate_data, axis=1)

        # Calculate exposure score (affected by coastal status and elevation)
        exposure_score = hazard_score * (1 + 0.5 * self.data['coastal'] - 0.005 * (self.data['elevation'] / 100))
        exposure_score = np.clip(exposure_score, 0, 1)  # Ensure values are between 0 and 1

# Naveen Yadav, [16-07-2025 15:51]
# Calculate vulnerability score (socioeconomic factors)
        vulnerability_score = np.mean(socio_data, axis=1)

        # Final risk score is a product of hazard, exposure, and vulnerability
        risk_score = hazard_score * exposure_score * vulnerability_score

        # Scale from 0-100 for easier interpretation
        risk_score = risk_score * 100

        # Add scores to dataframe
        self.data['hazard_score'] = hazard_score * 100
        self.data['exposure_score'] = exposure_score * 100
        self.data['vulnerability_score'] = vulnerability_score * 100
        self.data['risk_score'] = risk_score

        # Store risk scores
        self.risk_scores = self.data[['region', 'risk_score', 'hazard_score',
                                     'exposure_score', 'vulnerability_score']]

    def cluster_vulnerabilities(self, n_clusters=4):
        """
        Cluster regions by vulnerability profiles
        """
        # Select features for clustering
        features = ['temperature_increase', 'rainfall_change', 'sea_level_rise', 'extreme_events',
                   'infrastructure_quality', 'healthcare_access', 'coastal', 'elevation']

        # Scale features
        X = MinMaxScaler().fit_transform(self.data[features])

        # Apply KMeans clustering
        kmeans = KMeans(n_clusters=n_clusters, random_state=42)
        self.data['vulnerability_cluster'] = kmeans.fit_predict(X)

        # Analyze cluster centers to identify vulnerability profiles
        centers = pd.DataFrame(kmeans.cluster_centers_, columns=features)
        self.vulnerability_clusters = centers

        # Assign descriptive names to clusters
        cluster_descriptions = {
            0: "High climate hazard, adequate infrastructure",
            1: "Coastal with high sea-level rise risk",
            2: "Low elevation with infrastructure vulnerability",
            3: "Extreme event vulnerability with healthcare gaps"
        }

        # Add descriptions to data
        self.data['cluster_description'] = self.data['vulnerability_cluster'].map(cluster_descriptions)

    def generate_adaptation_strategies(self):
        """
        Generate adaptation strategies based on risk profiles
        """
        strategies = []

        for _, region in self.data.iterrows():
            region_strategies = []

            # High-risk areas need more comprehensive strategies
            if region['risk_score'] > 70:
                region_strategies.append("Comprehensive climate action plan with multi-hazard approach")
                region_strategies.append("Establish early warning systems for extreme events")

            # Infrastructure recommendations
            if region['infrastructure_quality'] < 5:
                region_strategies.append("Upgrade critical infrastructure to climate-resilient standards")

            # Coastal adaptations
            if region['coastal'] == 1:
                region_strategies.append("Implement coastal protection measures and managed retreat plans")

            # Healthcare improvements
            if region['healthcare_access'] < 50:
                region_strategies.append("Strengthen healthcare systems for climate-related health impacts")

            # Water management for rainfall changes
            if abs(region['rainfall_change']) > 15:
                strategy = "Develop water conservation systems" if region['rainfall_change'] < 0 else "Implement flood management infrastructure"
                region_strategies.append(strategy)

            strategies.append({
                'region': region['region'],
                'risk_score': region['risk_score'],
                'vulnerability_cluster': region['vulnerability_cluster'],
                'recommended_strategies': region_strategies
            })

        return pd.DataFrame(strategies)

def visualize_risk_map(self):
        """
        Create an interactive map showing risk levels
        """
        # Create a base map centered on the mean coordinates
        mean_lat = self.data['latitude'].mean()
        mean_lon = self.data['longitude'].mean()
        risk_map = folium.Map(location=[mean_lat, mean_lon], zoom_start=4)

        # Add heatmap layer
        heat_data = [[row['latitude'], row['longitude'], row['risk_score']]
                     for _, row in self.data.iterrows()]
        HeatMap(heat_data).add_to(risk_map)

        # Add markers for high-risk regions
        high_risk = self.data[self.data['risk_score'] > 70]
        for _, row in high_risk.iterrows():
            folium.Marker(
                location=[row['latitude'], row['longitude']],
                popup=f"Region: {row['region']}<br>"
                      f"Risk Score: {row['risk_score']:.1f}<br>"
                      f"Cluster: {row['cluster_description']}",
                icon=folium.Icon(color='red', icon='warning-sign')
            ).add_to(risk_map)

        return risk_map

    def generate_summary_report(self):
        """
        Generate a summary report of the risk analysis
        """
        avg_risk = self.data['risk_score'].mean()
        max_risk = self.data['risk_score'].max()
        max_risk_region = self.data.loc[self.data['risk_score'].idxmax(), 'region']

        high_risk_count = sum(self.data['risk_score'] > 70)
        medium_risk_count = sum((self.data['risk_score'] > 40) & (self.data['risk_score'] <= 70))
        low_risk_count = sum(self.data['risk_score'] <= 40)

        top_5_risk = self.data.nlargest(5, 'risk_score')[['region', 'risk_score', 'cluster_description']]

        report = {
            'average_risk_score': avg_risk,
            'maximum_risk_score': max_risk,
            'maximum_risk_region': max_risk_region,
            'risk_distribution': {
                'high_risk': high_risk_count,
                'medium_risk': medium_risk_count,
                'low_risk': low_risk_count
            },
            'top_5_at_risk': top_5_risk.to_dict('records'),
            'vulnerability_cluster_summary': self.data.groupby('vulnerability_cluster')['risk_score'].agg(['mean', 'count']).to_dict()
        }

        return report

    def plot_risk_distribution(self):
        """
        Create visualizations of risk distribution and factors
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))

        # Risk score distribution
        sns.histplot(self.data['risk_score'], kde=True, ax=axes[0, 0])
        axes[0, 0].set_title('Distribution of Climate Risk Scores')
        axes[0, 0].set_xlabel('Risk Score')

        # Risk components comparison
        risk_components = self.data[['hazard_score', 'exposure_score', 'vulnerability_score']]
        sns.boxplot(data=pd.melt(risk_components), x='variable', y='value', ax=axes[0, 1])
        axes[0, 1].set_title('Comparison of Risk Components')
        axes[0, 1].set_xlabel('Component')
        axes[0, 1].set_ylabel('Score')

        # Risk score by cluster
        sns.boxplot(x='vulnerability_cluster', y='risk_score', data=self.data, ax=axes[1, 0])
        axes[1, 0].set_title('Risk Scores by Vulnerability Cluster')
        axes[1, 0].set_xlabel('Cluster')
        axes[1, 0].set_ylabel('Risk Score')

        # Correlation heatmap
        corr_features = ['temperature_increase', 'rainfall_change', 'sea_level_rise', 'extreme_events',
                        'infrastructure_quality', 'healthcare_access', 'risk_score']
        corr = self.data[corr_features].corr()
        sns.heatmap(corr, annot=True, cmap='coolwarm', ax=axes[1, 1])
        axes[1, 1].set_title('Correlation Between Risk Factors')

        plt.tight_layout()
        return fig

# Example usage
def run_sample_analysis():
    # Initialize and load data
    analyzer = ClimateRiskAnalysis()
    analyzer.load_data()  # Uses sample data

    # Calculate risk scores
    analyzer.calculate_risk_scores()

    # Perform vulnerability clustering
    analyzer.cluster_vulnerabilities()

# Generate adaptation strategies
    strategies = analyzer.generate_adaptation_strategies()

    # Generate summary report
    report = analyzer.generate_summary_report()

    # Visualize results
    risk_map = analyzer.visualize_risk_map()
    risk_plot = analyzer.plot_risk_distribution()

    # Display results
    print("=== Climate Risk Analysis Results ===")
    print(f"Average Risk Score: {report['average_risk_score']:.2f}")
    print(f"Highest Risk Region: {report['maximum_risk_region']} (Score: {report['maximum_risk_score']:.2f})")
    print("\nRisk Distribution:")
    for category, count in report['risk_distribution'].items():
        print(f"  {category}: {count} regions")

    print("\nTop 5 At-Risk Regions:")
    for region in report['top_5_at_risk']:
        print(f"  {region['region']} - Risk Score: {region['risk_score']:.2f} - Profile: {region['cluster_description']}")

    print("\nSample Adaptation Strategies:")
    for _, strategy in strategies.head(3).iterrows():
        print(f"\nRegion: {strategy['region']} (Risk Score: {strategy['risk_score']:.2f})")
        for rec in strategy['recommended_strategies']:
            print(f"  - {rec}")

    return {
        'analyzer': analyzer,
        'risk_scores': analyzer.risk_scores,
        'vulnerability_clusters': analyzer.vulnerability_clusters,
        'adaptation_strategies': strategies,
        'summary_report': report,
        'risk_map': risk_map,
        'risk_plot': risk_plot
    }

if name == "main":
    results = run_sample_analysis()
    # Interactive visualizations would be displayed if run in a notebook environment
    # risk_map.save('climate_risk_map.html')
    # plt.savefig('climate_risk_analysis.png')