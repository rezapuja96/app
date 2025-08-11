import streamlit as st
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

class DataVisualizer:
    """Kelas untuk memvisualisasikan data dalam berbagai format."""
    
    @staticmethod
    def plot_data(df, chart_type, x_column, y_column):
        """
        Membuat dan menampilkan berbagai jenis grafik berdasarkan data dan pilihan pengguna.
        
        Args:
            df: DataFrame yang berisi data
            chart_type: Jenis grafik (Bar Chart, Line Chart, dll)
            x_column: Kolom untuk sumbu X
            y_column: Kolom untuk sumbu Y
            
        Returns:
            None (menampilkan grafik melalui st.pyplot)
        """
        plt.figure(figsize=(13, 8))
        plt.clf()
        
        x_is_categorical = df[x_column].dtype == 'object' or df[x_column].nunique() < 50
        y_is_numeric = pd.api.types.is_numeric_dtype(df[y_column])
        
        color_palette = plt.cm.Set3(np.linspace(0, 1, df[x_column].nunique()))
        
        try:
            if chart_type == "Bar Chart":
                DataVisualizer._create_bar_chart(df, x_column, y_column, x_is_categorical, y_is_numeric, color_palette)
            
            elif chart_type == "Grouped Bar Chart":
                DataVisualizer._create_grouped_bar_chart(df, x_column, y_column, x_is_categorical)
            
            elif chart_type == "Line Chart":
                DataVisualizer._create_line_chart(df, x_column, y_column, x_is_categorical, y_is_numeric)
            
            elif chart_type == "Pie Chart":
                DataVisualizer._create_pie_chart(df, x_column, color_palette)
            
            elif chart_type == "Scatter Plot":
                DataVisualizer._create_scatter_plot(df, x_column, y_column, x_is_categorical, y_is_numeric, color_palette)
            
            elif chart_type == "Histogram":
                DataVisualizer._create_histogram(df, y_column, y_is_numeric, color_palette)
            
            plt.tight_layout()
            if x_is_categorical:
                if df[x_column].nunique() > 10:
                    plt.xticks(rotation=90, ha='center')
                else:
                    plt.xticks(rotation=45, ha='right')
            
            plt.grid(True, linestyle='--', alpha=0.7)
            
            plt.title(f"{chart_type}: {x_column} vs {y_column}")
            
            st.pyplot(plt)
        
        except Exception as e:
            st.error(f"Error creating visualization: {e}")
            st.info("Tips: Coba pilih kolom atau jenis grafik yang berbeda. Pastikan kolom numerik digunakan untuk grafik yang memerlukannya.")

    @staticmethod
    def _create_bar_chart(df, x_column, y_column, x_is_categorical, y_is_numeric, color_palette):
        """Membuat bar chart."""
        if x_is_categorical:
            if y_is_numeric:
                grouped_data = df.groupby(x_column)[y_column].mean().reset_index()
                bars = plt.bar(grouped_data[x_column], grouped_data[y_column], color=color_palette)
                plt.ylabel(f"Mean of {y_column}")
                if df[x_column].nunique() <= 50:
                    plt.legend(bars, grouped_data[x_column])
            else:
                count_data = df.groupby(x_column)[y_column].count().reset_index()
                bars = plt.bar(count_data[x_column], count_data[y_column], color=color_palette)
                plt.ylabel("Count")
                if df[x_column].nunique() <= 50:
                    plt.legend(bars, count_data[x_column])
        else:
            if y_is_numeric:
                bins = np.linspace(df[x_column].min(), df[x_column].max(), 11)
                labels = [f"{bins[i]:.1f}-{bins[i+1]:.1f}" for i in range(len(bins)-1)]
                df['x_binned'] = pd.cut(df[x_column], bins=bins, labels=labels)
                grouped_data = df.groupby('x_binned')[y_column].mean().reset_index()
                bars = plt.bar(grouped_data['x_binned'], grouped_data[y_column], color=color_palette)
                plt.ylabel(f"Mean of {y_column}")
                plt.xticks(rotation=45, ha='right')
            else:
                plt.hist(df[x_column], bins=20)
                plt.ylabel("Count")
        plt.xlabel(x_column)

    @staticmethod
    def _create_grouped_bar_chart(df, x_column, y_column, x_is_categorical):
        """Membuat grouped bar chart."""
        if x_is_categorical:
            frekuensi = df.groupby([x_column, y_column]).size().unstack(fill_value=0)
            ax = frekuensi.plot(kind='bar', figsize=(10, 6))
            
            plt.title(f"Jumlah {y_column} per {x_column}")
            plt.ylabel("Jumlah")
            plt.xlabel(x_column)
            plt.xticks(rotation=45, ha='right')
            plt.legend(title=y_column)
            plt.grid(True, linestyle='--', alpha=0.7)
            plt.tight_layout()
        else:
            st.warning(f"Grouped Bar Chart membutuhkan kolom kategorikal untuk sumbu X. Kolom {x_column} bukan kategorikal.")

    @staticmethod
    def _create_line_chart(df, x_column, y_column, x_is_categorical, y_is_numeric):
        """Membuat line chart."""
        if not y_is_numeric:
            st.warning(f"Kolom '{y_column}' bukan numerik. Menggunakan hitungan sebagai gantinya.")
            if x_is_categorical:
                count_data = df[x_column].value_counts().sort_index()
                plt.plot(count_data.index, count_data.values, marker='o')
            else:
                plt.hist(df[x_column], bins=20)
            plt.ylabel("Count")
        else:
            if x_is_categorical:
                grouped_data = df.groupby(x_column)[y_column].mean().reset_index()
                grouped_data = grouped_data.sort_values(by=x_column)
                plt.plot(grouped_data[x_column], grouped_data[y_column], marker='o')
            else:
                grouped_data = df.groupby(x_column)[y_column].agg(['mean', 'count']).reset_index()
                grouped_data = grouped_data.sort_values(by=x_column)
                plt.plot(grouped_data[x_column], grouped_data['mean'], marker='o')
                
                if grouped_data['count'].nunique() == 1:
                    plt.annotate(f'Jumlah data per tahun: {grouped_data["count"].iloc[0]}', 
                               xy=(0.02, 0.98), xycoords='axes fraction',
                               ha='left', va='top')
                for x, y, count in zip(grouped_data[x_column], grouped_data['mean'], grouped_data['count']):
                    plt.annotate(f'n={count}', (x, y), textcoords="offset points", xytext=(0,10), ha='center')
            
            plt.ylabel(f"Average {y_column}")
        plt.xlabel(x_column)

    @staticmethod
    def _create_pie_chart(df, x_column, color_palette):
        """Membuat pie chart."""
        value_counts = df[x_column].value_counts()
        if len(value_counts) > 8:
            other_count = value_counts[8:].sum()
            value_counts = value_counts[:8]
            value_counts['Others'] = other_count
            plt.title(f"Top 8 {x_column} categories (+ Others)")
        plt.pie(value_counts, labels=value_counts.index, autopct='%1.1f%%', colors=color_palette[:len(value_counts)])
        plt.axis('equal')

    @staticmethod
    def _create_scatter_plot(df, x_column, y_column, x_is_categorical, y_is_numeric, color_palette):
        """Membuat scatter plot."""
        if not x_is_categorical and y_is_numeric:
            plt.scatter(df[x_column], df[y_column], alpha=0.5, c=color_palette[0])
        else:
            st.warning("Scatter plot bekerja paling baik dengan kolom numerik. Mengkonversi ke plot kategorikal.")
            if x_is_categorical:
                sns.stripplot(x=x_column, y=y_column if y_is_numeric else None, data=df, palette='Set3')
            else:
                sns.stripplot(x=y_column, y=x_column, data=df, palette='Set3')
        plt.xlabel(x_column)
        plt.ylabel(y_column)

    @staticmethod
    def _create_histogram(df, y_column, y_is_numeric, color_palette):
        """Membuat histogram."""
        if y_is_numeric:
            plt.hist(df[y_column], bins=20, color=color_palette[0], alpha=0.7)
            plt.xlabel(y_column)
            plt.ylabel("Frequency")
            plt.title(f"Histogram of {y_column}")
        else:
            st.warning("Histogram membutuhkan kolom numerik untuk visualisasi.")

    @staticmethod
    def plot_pmt_results(summary_data, group_name):
        """
        Membuat dan menampilkan bar chart dari data ringkasan PMT.
        
        Args:
            summary_data: Dictionary berisi kategori kesejahteraan dan jumlahnya
            group_name: Nama kelompok yang dianalisis
            
        Returns:
            None (menampilkan grafik melalui st.pyplot)
        """
        try:
            categories = list(summary_data.keys())
            counts = list(summary_data.values())
            if sum(counts) == 0:
                st.warning("Data hasil analisis tidak ditemukan atau nol, visualisasi tidak dapat dibuat.")
                return
            plt.figure(figsize=(10, 6)); plt.clf()
            colors = ['#FF6B6B', '#FFD166', '#06D6A0']
            bars = plt.bar(categories, counts, color=colors)
            plt.title(f"Distribusi Kesejahteraan di {group_name}")
            plt.ylabel("Jumlah Keluarga")
            plt.xlabel("Kategori Kesejahteraan")
            plt.grid(axis='y', linestyle='--', alpha=0.7)
            for bar in bars:
                yval = bar.get_height()
                plt.text(bar.get_x() + bar.get_width()/2.0, yval, int(yval), va='bottom', ha='center')
            st.pyplot(plt)
        except Exception as e:
            st.error(f"Gagal membuat visualisasi hasil PMT: {e}")