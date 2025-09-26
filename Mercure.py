import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

class MercuryDataAnalyzer:
    def __init__(self, data_type):
        self.data_type = data_type
        self.colors = ['#8B8989', '#696969', '#808080', '#A9A9A9', '#C0C0C0', 
                      '#D3D3D3', '#DCDCDC', '#E5E5E5', '#F0F0F0', '#F5F5F5']
        
        self.start_year = 1974  # Mariner 10 - première mission vers Mercure
        self.end_year = 2025
        
        # Configuration spécifique pour chaque type de données mercuriennes
        self.config = self._get_mercury_config()
        
    def _get_mercury_config(self):
        """Retourne la configuration spécifique pour chaque type de données mercuriennes"""
        configs = {
            "temperature": {
                "base_value": 167,
                "cycle_years": 0.24,  # Jour mercurien en années terrestres
                "amplitude": 283,
                "trend": "extreme",
                "unit": "°C",
                "description": "Température de surface (moyenne)"
            },
            "surface_composition": {
                "base_value": 70,
                "cycle_years": 88,  # Année mercurienne en jours terrestres
                "amplitude": 5,
                "trend": "stable",
                "unit": "% silicates",
                "description": "Composition de surface"
            },
            "magnetic_field": {
                "base_value": 300,
                "cycle_years": 0.24,
                "amplitude": 50,
                "trend": "dipolaire",
                "unit": "nT",
                "description": "Champ magnétique"
            },
            "exosphere": {
                "base_value": 0.001,
                "cycle_years": 88,
                "amplitude": 0.002,
                "trend": "variable",
                "unit": "pression (nPa)",
                "description": "Pression de l'exosphère"
            },
            "iron_core": {
                "base_value": 75,
                "cycle_years": 1000,  # Échelle géologique
                "amplitude": 2,
                "trend": "stable",
                "unit": "% du rayon",
                "description": "Taille du noyau de fer"
            },
            "solar_radiation": {
                "base_value": 9126,
                "cycle_years": 11.0,
                "amplitude": 500,
                "trend": "cyclique",
                "unit": "W/m²",
                "description": "Radiation solaire en surface"
            },
            "orbital_eccentricity": {
                "base_value": 0.2056,
                "cycle_years": 100000,  # Échelle très longue
                "amplitude": 0.01,
                "trend": "seculaire",
                "unit": "excentricité",
                "description": "Excentricité orbitale"
            },
            "spin_orbit_resonance": {
                "base_value": 1.5,
                "cycle_years": 0.24,
                "amplitude": 0.1,
                "trend": "resonance_3:2",
                "unit": "ratio",
                "description": "Résonance spin-orbite 3:2"
            },
            "crater_density": {
                "base_value": 85,
                "cycle_years": 1000000,  # Échelle géologique
                "amplitude": 5,
                "trend": "accumulation",
                "unit": "craters/km²",
                "description": "Densité de cratères"
            },
            # Configuration par défaut
            "default": {
                "base_value": 100,
                "cycle_years": 88,
                "amplitude": 20,
                "trend": "stable",
                "unit": "Unités",
                "description": "Données mercuriennes génériques"
            }
        }
        
        return configs.get(self.data_type, configs["default"])
    
    def generate_mercury_data(self):
        """Génère des données mercuriennes simulées basées sur les caractéristiques uniques de Mercure"""
        print(f"☿ Génération des données mercuriennes pour {self.config['description']}...")
        
        # Créer une base de données annuelle (en années terrestres)
        dates = pd.date_range(start=f'{self.start_year}-01-01', 
                             end=f'{self.end_year}-12-31', freq='Y')
        
        data = {'Earth_Year': [date.year for date in dates]}
        data['Mercury_Year'] = self._earth_to_mercury_years(dates)
        data['Solar_Distance'] = self._simulate_solar_distance(dates)
        
        # Données principales basées sur les cycles mercuriens
        data['Base_Value'] = self._simulate_mercury_cycle(dates)
        data['Day_Night_Cycle'] = self._simulate_day_night_cycle(dates)
        data['Solar_Conjunction'] = self._simulate_solar_conjunction(dates)
        data['Orbital_Position'] = self._simulate_orbital_position(dates)
        
        # Variations spécifiques à Mercure
        data['Temperature_Extremes'] = self._simulate_temperature_extremes(dates)
        data['Solar_Tidal_Effects'] = self._simulate_solar_tidal_effects(dates)
        data['Geological_Activity'] = self._simulate_geological_activity(dates)
        
        # Données dérivées
        data['Smoothed_Value'] = self._simulate_smoothed_data(dates)
        data['Short_Term_Variation'] = self._simulate_short_term_variation(dates)
        data['Long_Term_Trend'] = self._simulate_long_term_trend(dates)
        
        # Indices mercuriens complémentaires
        data['Mercury_Index'] = self._simulate_mercury_index(dates)
        data['Observation_Quality'] = self._simulate_observation_quality(dates)
        data['Future_Prediction'] = self._simulate_future_prediction(dates)
        
        df = pd.DataFrame(data)
        
        # Ajouter des événements mercuriens historiques
        self._add_mercury_events(df)
        
        return df
    
    def _earth_to_mercury_years(self, dates):
        """Convertit les années terrestres en années mercuriennes"""
        mercury_years = []
        mercury_year_duration = 88 / 365.25  # 88 jours terrestres en années
        
        for date in dates:
            earth_year = date.year
            mercury_year = (earth_year - self.start_year) / mercury_year_duration
            mercury_years.append(mercury_year)
        
        return mercury_years
    
    def _simulate_solar_distance(self, dates):
        """Simule la distance variable au Soleil due à l'orbite excentrique"""
        distances = []
        for date in dates:
            earth_year = date.year
            # Variation due à l'excentricité orbitale (0.31-0.47 UA)
            base_distance = 0.39  # UA
            eccentricity_variation = 0.08 * np.sin(2 * np.pi * (earth_year - self.start_year) / 88 * 365.25)
            distance = base_distance + eccentricity_variation
            distances.append(distance)
        
        return distances
    
    def _simulate_mercury_cycle(self, dates):
        """Simule le cycle mercurien principal"""
        base_value = self.config["base_value"]
        cycle_years = self.config["cycle_years"]
        amplitude = self.config["amplitude"]
        
        values = []
        for i, date in enumerate(dates):
            earth_year = date.year
            
            # Cycle diurne mercurien (176 jours terrestres = 2 années mercuriennes)
            mercury_day_phase = (earth_year - self.start_year) % 0.24
            day_cycle = np.sin(2 * np.pi * mercury_day_phase / 0.24)
            
            # Cycle orbital (88 jours terrestres)
            orbital_phase = (earth_year - self.start_year) % (88/365.25)
            orbital_cycle = np.cos(2 * np.pi * orbital_phase / (88/365.25))
            
            # Résonance spin-orbite 3:2
            resonance_phase = (earth_year - self.start_year) % (0.24)
            resonance_cycle = np.sin(3 * np.pi * resonance_phase / 0.24)
            
            if self.config["trend"] == "extreme":
                value = base_value + amplitude * day_cycle
            elif self.config["trend"] == "resonance_3:2":
                value = base_value + amplitude * resonance_cycle
            elif self.config["trend"] == "seculaire":
                value = base_value + amplitude * 0.01 * (earth_year - self.start_year) / 100
            else:
                value = base_value + amplitude * 0.3 * orbital_cycle
            
            # Bruit naturel mercurien
            noise = np.random.normal(0, amplitude * 0.05)
            values.append(value + noise)
        
        return values
    
    def _simulate_day_night_cycle(self, dates):
        """Simule les variations jour/nuit extrêmes de Mercure"""
        cycles = []
        for date in dates:
            earth_year = date.year
            # Cycle de 176 jours terrestres (jour mercurien)
            day_phase = (earth_year - self.start_year) % 0.24
            cycle_value = np.sin(2 * np.pi * day_phase / 0.24)
            cycles.append(cycle_value)
        
        return cycles
    
    def _simulate_solar_conjunction(self, dates):
        """Simule les périodes de conjonction solaire (difficultés d'observation)"""
        conjunctions = []
        for date in dates:
            earth_year = date.year
            # Conjonction tous les 116 jours (période synodique)
            synodic_phase = (earth_year - self.start_year) % (116/365.25)
            if synodic_phase < 0.05:  # Période de conjonction
                conjunction_factor = 0.1
            else:
                conjunction_factor = 1.0
            conjunctions.append(conjunction_factor)
        
        return conjunctions
    
    def _simulate_orbital_position(self, dates):
        """Simule la position orbitale (0-1)"""
        positions = []
        for date in dates:
            earth_year = date.year
            position = (earth_year - self.start_year) % (88/365.25) / (88/365.25)
            positions.append(position)
        
        return positions
    
    def _simulate_temperature_extremes(self, dates):
        """Simule les extrêmes de température mercurienne"""
        extremes = []
        for date in dates:
            earth_year = date.year
            # Variation entre -173°C et 427°C
            day_phase = (earth_year - self.start_year) % 0.24
            temperature_range = 300 * np.sin(2 * np.pi * day_phase / 0.24) + 127
            extremes.append(temperature_range)
        
        return extremes
    
    def _simulate_solar_tidal_effects(self, dates):
        """Simule les effets de marée solaire"""
        tidal_effects = []
        for date in dates:
            earth_year = date.year
            # Effets de marée variables avec la distance
            distance = 0.39 + 0.08 * np.sin(2 * np.pi * (earth_year - self.start_year) / (88/365.25))
            tidal_force = 1.0 / (distance ** 3)  # Force de marée ∝ 1/distance³
            tidal_effects.append(tidal_force)
        
        return tidal_effects
    
    def _simulate_geological_activity(self, dates):
        """Simule l'activité géologique résiduelle"""
        activities = []
        for date in dates:
            earth_year = date.year
            # Activité géologique faible mais présente
            if earth_year < 2000:
                activity = 0.1  # Faible connaissance avant MESSENGER
            else:
                activity = 0.3 + 0.01 * (earth_year - 2000)  # Meilleure compréhension
            activities.append(activity)
        
        return activities
    
    def _simulate_smoothed_data(self, dates):
        """Simule des données lissées"""
        base_cycle = self._simulate_mercury_cycle(dates)
        
        smoothed = []
        window_size = 5  # 5 années terrestres
        
        for i in range(len(base_cycle)):
            start_idx = max(0, i - window_size//2)
            end_idx = min(len(base_cycle), i + window_size//2 + 1)
            window = base_cycle[start_idx:end_idx]
            smoothed.append(np.mean(window))
        
        return smoothed
    
    def _simulate_short_term_variation(self, dates):
        """Simule les variations à court terme (journalières)"""
        variations = []
        for date in dates:
            earth_year = date.year
            # Variation journalière
            daily_variation = 0.3 * np.sin(2 * np.pi * (earth_year - self.start_year) / 0.24)
            variations.append(1 + daily_variation)
        
        return variations
    
    def _simulate_long_term_trend(self, dates):
        """Simule les tendances à long terme"""
        trends = []
        for i, date in enumerate(dates):
            earth_year = date.year
            years_since_start = earth_year - self.start_year
            
            if self.config["trend"] == "seculaire":
                trend = 1.0 + 0.001 * years_since_start
            else:
                trend = 1.0 + 0.0001 * years_since_start
            
            trends.append(trend)
        
        return trends
    
    def _simulate_mercury_index(self, dates):
        """Simule un indice mercurien composite"""
        indices = []
        base_cycle = self._simulate_mercury_cycle(dates)
        temperature_extremes = self._simulate_temperature_extremes(dates)
        solar_effects = self._simulate_solar_tidal_effects(dates)
        
        for i in range(len(dates)):
            # Indice composite pondéré
            index = (base_cycle[i] * 0.4 + 
                    temperature_extremes[i] * 0.3 +
                    solar_effects[i] * 50 * 0.3)
            indices.append(index)
        
        return indices
    
    def _simulate_observation_quality(self, dates):
        """Simule la qualité d'observation (0-100)"""
        qualities = []
        solar_conjunctions = self._simulate_solar_conjunction(dates)
        
        for conjunction_factor in solar_conjunctions:
            # Qualité basée sur la position orbitale
            quality = 100 * conjunction_factor
            qualities.append(quality)
        
        return qualities
    
    def _simulate_future_prediction(self, dates):
        """Simule des prédictions futures"""
        predictions = []
        base_cycle = self._simulate_mercury_cycle(dates)
        long_term_trend = self._simulate_long_term_trend(dates)
        
        for i, date in enumerate(dates):
            earth_year = date.year
            current_value = base_cycle[i]
            trend_factor = long_term_trend[i]
            
            if earth_year > 2020:  # Période de prédiction
                # Ajouter une incertitude croissante
                years_since_2020 = earth_year - 2020
                uncertainty = 0.03 * years_since_2020
                prediction = current_value * trend_factor * (1 + np.random.normal(0, uncertainty))
            else:
                prediction = current_value
            
            predictions.append(prediction)
        
        return predictions
    
    def _add_mercury_events(self, df):
        """Ajoute des événements mercuriens historiques significatifs"""
        for i, row in df.iterrows():
            earth_year = row['Earth_Year']
            
            # Événements d'exploration de Mercure
            if earth_year == 1974:
                # Mariner 10 - premier survol
                df.loc[i, 'Observation_Quality'] = 30
                df.loc[i, 'Base_Value'] *= 1.5  # Premières données
            
            elif earth_year == 1975:
                # Mariner 10 - deuxième et troisième survols
                df.loc[i, 'Observation_Quality'] = 40
            
            elif 2008 <= earth_year <= 2009:
                # MESSENGER - premier survol
                df.loc[i, 'Observation_Quality'] = 70
                df.loc[i, 'Base_Value'] *= 1.8  # Données détaillées
            
            elif earth_year == 2011:
                # MESSENGER - insertion orbitale
                df.loc[i, 'Observation_Quality'] = 95
                df.loc[i, 'Base_Value'] *= 2.0  # Données complètes
            
            elif 2011 <= earth_year <= 2015:
                # Mission MESSENGER en orbite
                df.loc[i, 'Observation_Quality'] = 100
                if earth_year == 2015:
                    df.loc[i, 'Base_Value'] *= 1.1  # Fin de mission
            
            elif earth_year == 2018:
                # BepiColombo lancée
                df.loc[i, 'Observation_Quality'] = 60
            
            elif earth_year == 2021:
                # BepiColombo - premier survol
                df.loc[i, 'Observation_Quality'] = 80
            
            elif earth_year == 2025:
                # BepiColombo - insertion orbitale (prévue)
                df.loc[i, 'Observation_Quality'] = 100
                df.loc[i, 'Base_Value'] *= 1.2
            
            # Périodes d'observation favorables
            if earth_year in [1997, 2003, 2006, 2013, 2020]:
                # Maximum d'élongation est
                df.loc[i, 'Observation_Quality'] = min(100, df.loc[i, 'Observation_Quality'] * 1.3)
    
    def create_mercury_analysis(self, df):
        """Crée une analyse complète des données mercuriennes"""
        plt.style.use('dark_background')
        fig = plt.figure(figsize=(20, 28))
        
        # 1. Cycle mercurien principal
        ax1 = plt.subplot(5, 2, 1)
        self._plot_mercury_cycle(df, ax1)
        
        # 2. Qualité d'observation
        ax2 = plt.subplot(5, 2, 2)
        self._plot_observation_quality(df, ax2)
        
        # 3. Variations jour/nuit
        ax3 = plt.subplot(5, 2, 3)
        self._plot_day_night_variations(df, ax3)
        
        # 4. Effets de marée solaire
        ax4 = plt.subplot(5, 2, 4)
        self._plot_solar_tidal_effects(df, ax4)
        
        # 5. Position orbitale
        ax5 = plt.subplot(5, 2, 5)
        self._plot_orbital_position(df, ax5)
        
        # 6. Données lissées
        ax6 = plt.subplot(5, 2, 6)
        self._plot_smoothed_data_plot(df, ax6)
        
        # 7. Extrêmes de température
        ax7 = plt.subplot(5, 2, 7)
        self._plot_temperature_extremes(df, ax7)
        
        # 8. Distance au Soleil
        ax8 = plt.subplot(5, 2, 8)
        self._plot_solar_distance(df, ax8)
        
        # 9. Indice mercurien
        ax9 = plt.subplot(5, 2, 9)
        self._plot_mercury_index(df, ax9)
        
        # 10. Prédictions futures
        ax10 = plt.subplot(5, 2, 10)
        self._plot_future_predictions(df, ax10)
        
        plt.suptitle(f'Analyse des Données Mercuriennes: {self.config["description"]} ({self.start_year}-{self.end_year})', 
                    fontsize=16, fontweight='bold', color='#8B8989')
        plt.tight_layout()
        plt.savefig(f'mercury_{self.data_type}_analysis.png', dpi=300, bbox_inches='tight', 
                   facecolor='black', edgecolor='none')
        plt.show()
        
        # Générer les insights
        self._generate_mercury_insights(df)
    
    def _plot_mercury_cycle(self, df, ax):
        """Plot du cycle mercurien principal"""
        ax.plot(df['Earth_Year'], df['Base_Value'], label='Valeur de base', 
               linewidth=2, color='#8B8989', alpha=0.9)
        
        ax.set_title(f'Cycle Mercurien Principal - {self.config["description"]}', 
                    fontsize=12, fontweight='bold', color='#8B8989')
        ax.set_ylabel(self.config["unit"], color='#8B8989')
        ax.tick_params(axis='y', labelcolor='#8B8989')
        ax.grid(True, alpha=0.2, color='white')
        ax.set_facecolor('black')
        
        # Ajouter des annotations pour les missions
        missions = {
            1974: 'Mariner 10\n1er survol',
            2008: 'MESSENGER\n1er survol',
            2011: 'MESSENGER\norbite',
            2021: 'BepiColombo\nsurvol',
            2025: 'BepiColombo\norbite'
        }
        
        for year, label in missions.items():
            if year in df['Earth_Year'].values:
                y_val = df.loc[df['Earth_Year'] == year, 'Base_Value'].values[0]
                ax.annotate(label, xy=(year, y_val), xytext=(year, y_val*1.1),
                           arrowprops=dict(arrowstyle='->', color='yellow'),
                           color='yellow', fontsize=8, ha='center')
    
    def _plot_observation_quality(self, df, ax):
        """Plot de la qualité d'observation"""
        ax.fill_between(df['Earth_Year'], df['Observation_Quality'], alpha=0.7, 
                       color='#696969', label='Qualité d\'observation')
        
        ax.set_title('Qualité d\'Observation depuis la Terre', fontsize=12, fontweight='bold', color='#8B8989')
        ax.set_ylabel('Qualité (%)', color='#696969')
        ax.set_xlabel('Année Terrestre', color='white')
        ax.set_ylim(0, 100)
        ax.tick_params(axis='y', labelcolor='#696969')
        ax.tick_params(axis='x', labelcolor='white')
        ax.grid(True, alpha=0.2, color='white')
        ax.set_facecolor('black')
    
    def _plot_day_night_variations(self, df, ax):
        """Plot des variations jour/nuit"""
        ax.plot(df['Earth_Year'], df['Day_Night_Cycle'], label='Cycle jour/nuit', 
               color='#FF8C00', alpha=0.7, linewidth=2)
        
        ax.set_title('Cycle Jour/Nuit Mercurien (176 jours terrestres)', fontsize=12, fontweight='bold', color='#8B8989')
        ax.set_ylabel('Amplitude du cycle', color='white')
        ax.legend()
        ax.grid(True, alpha=0.2, color='white')
        ax.set_facecolor('black')
        ax.tick_params(colors='white')
    
    def _plot_solar_tidal_effects(self, df, ax):
        """Plot des effets de marée solaire"""
        ax.plot(df['Earth_Year'], df['Solar_Tidal_Effects'], label='Effets de marée solaire', 
               linewidth=2, color='#FF4500')
        
        ax.set_title('Effets de Marée Solaire sur Mercure', fontsize=12, fontweight='bold', color='#8B8989')
        ax.set_ylabel('Force relative', color='white')
        ax.legend()
        ax.grid(True, alpha=0.2, color='white')
        ax.set_facecolor('black')
        ax.tick_params(colors='white')
    
    def _plot_orbital_position(self, df, ax):
        """Plot de la position orbitale"""
        scatter = ax.scatter(df['Earth_Year'], df['Orbital_Position'], c=df['Orbital_Position'], 
                           cmap='viridis', alpha=0.7, s=30)
        
        ax.set_title('Position Orbitale de Mercure (0-1)', fontsize=12, fontweight='bold', color='#8B8989')
        ax.set_ylabel('Position orbitale', color='white')
        ax.set_xlabel('Année Terrestre', color='white')
        plt.colorbar(scatter, ax=ax, label='Position')
        ax.grid(True, alpha=0.2, color='white')
        ax.set_facecolor('black')
        ax.tick_params(colors='white')
    
    def _plot_smoothed_data_plot(self, df, ax):
        """Plot des données lissées"""
        ax.plot(df['Earth_Year'], df['Base_Value'], label='Données brutes', 
               alpha=0.5, color='#696969')
        ax.plot(df['Earth_Year'], df['Smoothed_Value'], label='Données lissées (5 ans)', 
               linewidth=2, color='#00FF7F')
        
        ax.set_title('Données Brutes vs Lissées', fontsize=12, fontweight='bold', color='#8B8989')
        ax.set_ylabel(self.config["unit"], color='white')
        ax.legend()
        ax.grid(True, alpha=0.2, color='white')
        ax.set_facecolor('black')
        ax.tick_params(colors='white')
    
    def _plot_temperature_extremes(self, df, ax):
        """Plot des extrêmes de température"""
        ax.fill_between(df['Earth_Year'], df['Temperature_Extremes'], alpha=0.6, 
                       color='#FF6347', label='Plage de température')
        
        ax.set_title('Extrêmes de Température Mercurienne (-173°C à 427°C)', fontsize=12, fontweight='bold', color='#8B8989')
        ax.set_ylabel('Température (°C)', color='white')
        ax.grid(True, alpha=0.2, color='white')
        ax.set_facecolor('black')
        ax.tick_params(colors='white')
    
    def _plot_solar_distance(self, df, ax):
        """Plot de la distance au Soleil"""
        ax.plot(df['Earth_Year'], df['Solar_Distance'], label='Distance au Soleil', 
               linewidth=2, color='#FFD700')
        
        ax.set_title('Distance Variable au Soleil (0.31-0.47 UA)', fontsize=12, fontweight='bold', color='#8B8989')
        ax.set_ylabel('Distance (UA)', color='white')
        ax.grid(True, alpha=0.2, color='white')
        ax.set_facecolor('black')
        ax.tick_params(colors='white')
    
    def _plot_mercury_index(self, df, ax):
        """Plot de l'indice mercurien composite"""
        ax.plot(df['Earth_Year'], df['Mercury_Index'], label='Indice mercurien composite', 
               linewidth=2, color='#DA70D6')
        
        ax.set_title('Indice Mercurien Composite', fontsize=12, fontweight='bold', color='#8B8989')
        ax.set_ylabel('Valeur de l\'indice', color='white')
        ax.grid(True, alpha=0.2, color='white')
        ax.set_facecolor('black')
        ax.tick_params(colors='white')
    
    def _plot_future_predictions(self, df, ax):
        """Plot des prédictions futures"""
        ax.plot(df['Earth_Year'], df['Base_Value'], label='Données historiques', 
               color='#696969', alpha=0.7)
        ax.plot(df['Earth_Year'], df['Future_Prediction'], label='Projections', 
               linewidth=2, color='#00FFFF', linestyle='--')
        
        ax.axvline(x=2020, color='yellow', linestyle=':', alpha=0.7, label='Début des prédictions')
        
        ax.set_title('Données Historiques et Projections Futures', fontsize=12, fontweight='bold', color='#8B8989')
        ax.set_ylabel(self.config["unit"], color='white')
        ax.legend()
        ax.grid(True, alpha=0.2, color='white')
        ax.set_facecolor('black')
        ax.tick_params(colors='white')
    
    def _generate_mercury_insights(self, df):
        """Génère des insights analytiques sur les données mercuriennes"""
        print(f"☿ INSIGHTS ANALYTIQUES - {self.config['description']}")
        print("=" * 70)
        
        # 1. Statistiques de base
        print("\n1. 📊 STATISTIQUES FONDAMENTALES:")
        avg_value = df['Base_Value'].mean()
        max_value = df['Base_Value'].max()
        min_value = df['Base_Value'].min()
        current_value = df['Base_Value'].iloc[-1]
        
        print(f"Valeur moyenne: {avg_value:.2f} {self.config['unit']}")
        print(f"Valeur maximale: {max_value:.2f} {self.config['unit']}")
        print(f"Valeur minimale: {min_value:.2f} {self.config['unit']}")
        print(f"Valeur actuelle: {current_value:.2f} {self.config['unit']}")
        
        # 2. Caractéristiques orbitales uniques
        print("\n2. 🌀 CARACTÉRISTIQUES ORBITALES UNIQUES:")
        orbital_eccentricity = 0.2056
        solar_distance_avg = 0.39  # UA
        orbital_period = 88  # jours terrestres
        rotation_period = 58.6  # jours terrestres
        
        print(f"Excentricité orbitale: {orbital_eccentricity} (la plus élevée du système solaire)")
        print(f"Distance moyenne au Soleil: {solar_distance_avg} UA")
        print(f"Période orbitale: {orbital_period} jours terrestres")
        print(f"Période de rotation: {rotation_period} jours terrestres")
        print(f"Résonance spin-orbite: 3:2 (unique dans le système solaire)")
        
        # 3. Conditions extrêmes
        print("\n3. 🌡️ CONDITIONS EXTRÊMES:")
        print("• Température diurne: jusqu'à 427°C")
        print("• Température nocturne: jusqu'à -173°C")
        print("• Amplitude thermique: 600°C (la plus grande du système solaire)")
        print("• Radiation solaire: 6-14× celle de la Terre")
        
        # 4. Structure interne
        print("\n4. 🪨 STRUCTURE INTERNE:")
        print("• Noyau de fer: ~75% du rayon planétaire")
        print("• Champ magnétique: ~1% de celui de la Terre")
        print("• Contraction planétaire: ~7 km de réduction de rayon")
        print("• Faible activité géologique actuelle")
        
        # 5. Exploration historique
        print("\n5. 🚀 HISTORIQUE D'EXPLORATION:")
        print("• 1974-1975: Mariner 10 (NASA) - 3 survols")
        print("• 2008-2015: MESSENGER (NASA) - orbiteur")
        print("• 2018-2025: BepiColombo (ESA/JAXA) - mission en cours")
        print("• Seulement 3 missions à ce jour (difficulté d'accès)")
        
        # 6. Défis scientifiques
        print("\n6. 🎯 DÉFIS SCIENTIFIQUES:")
        print("• Énorme variation de température")
        print("• Environnement de radiation intense")
        print("• Delta-v important pour l'insertion orbitale")
        print("• Périodes de conjonction solaire")
        print("• Résonance orbitale complexe")
        
        # 7. Découvertes clés
        print("\n7. 🔍 DÉCOUVERTES CLÉS:")
        print("• Glace d'eau dans les cratères polaires")
        print("• Volatils dans les régions ombragées")
        print("• Contraction thermique importante")
        print("• Champ magnétique dipolaire")
        print("• Surface riche en soufre")
        
        # 8. Perspectives futures
        print("\n8. 🔮 PERSPECTIVES FUTURES:")
        print("• BepiColombo: étude complète (2025-2027)")
        print("• Recherche de glace aux pôles")
        print("• Étude du noyau et du champ magnétique")
        print("• Mission de retour d'échantillons potentielle")
        print("• Base scientifique permanente improbable")

def main():
    """Fonction principale pour l'analyse des données mercuriennes"""
    # Types de données mercuriennes disponibles
    mercury_data_types = [
        "temperature", "surface_composition", "magnetic_field", "exosphere",
        "iron_core", "solar_radiation", "orbital_eccentricity", 
        "spin_orbit_resonance", "crater_density"
    ]
    
    print("☿ ANALYSE DES DONNÉES NUMÉRIQUES DE MERCURE (1974-2025)")
    print("=" * 65)
    
    # Demander à l'utilisateur de choisir un type de données
    print("Types de données mercuriennes disponibles:")
    for i, data_type in enumerate(mercury_data_types, 1):
        analyzer_temp = MercuryDataAnalyzer(data_type)
        print(f"{i}. {analyzer_temp.config['description']}")
    
    try:
        choix = int(input("\nChoisissez le numéro du type de données à analyser: "))
        if choix < 1 or choix > len(mercury_data_types):
            raise ValueError
        selected_type = mercury_data_types[choix-1]
    except (ValueError, IndexError):
        print("Choix invalide. Sélection de la température par défaut.")
        selected_type = "temperature"
    
    # Initialiser l'analyseur
    analyzer = MercuryDataAnalyzer(selected_type)
    
    # Générer les données
    mercury_data = analyzer.generate_mercury_data()
    
    # Sauvegarder les données
    output_file = f'mercury_{selected_type}_data_1974_2025.csv'
    mercury_data.to_csv(output_file, index=False)
    print(f"💾 Données sauvegardées: {output_file}")
    
    # Aperçu des données
    print("\n👀 Aperçu des données:")
    print(mercury_data[['Earth_Year', 'Mercury_Year', 'Base_Value', 'Observation_Quality', 'Mercury_Index']].head())
    
    # Créer l'analyse
    print("\n📈 Création de l'analyse des données mercuriennes...")
    analyzer.create_mercury_analysis(mercury_data)
    
    print(f"\n✅ Analyse des données {analyzer.config['description']} terminée!")
    print(f"📊 Période: {analyzer.start_year}-{analyzer.end_year} (années terrestres)")
    print(f"☿ Couverture: ~{(2025-1974)/(88/365.25):.1f} années mercuriennes")
    print("🌡️ Données: Température, orbite, structure, exploration")

if __name__ == "__main__":
    main()