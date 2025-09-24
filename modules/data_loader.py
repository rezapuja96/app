import pandas as pd
try:
    import mysql.connector
    MYSQL_AVAILABLE = True
except ImportError:
    MYSQL_AVAILABLE = False
import streamlit as st

class DataLoader:
    """Kelas untuk memuat data dari berbagai sumber."""
    
    @staticmethod
    def from_csv(uploaded_file):
        """
        Membaca data dari file CSV yang diunggah.
        
        Args:
            uploaded_file: File CSV yang diunggah melalui st.file_uploader
            
        Returns:
            pd.DataFrame: DataFrame Pandas atau DataFrame kosong jika terjadi error
        """
        try:
            df = pd.read_csv(uploaded_file)
            return df
        except Exception as e:
            st.error(f"Error membaca file CSV: {e}")
            return pd.DataFrame()
    
    @staticmethod
    def connect_to_mysql(host, user, password, database=None):
        """
        Membangun koneksi ke database MySQL.
        
        Args:
            host: Hostname MySQL
            user: Username MySQL
            password: Password MySQL
            database: Nama database (opsional)
            
        Returns:
            Connection: Objek koneksi MySQL atau None jika terjadi error
        """
        try:
            conn = mysql.connector.connect(
                host=host,
                user=user,
                password=password,
                database=database if database else None
            )
            return conn
        except Exception as e:
            st.error(f"Error koneksi ke MySQL: {e}")
            return None
    
    @staticmethod
    def get_databases(connection):
        """
        Mendapatkan daftar database dari koneksi MySQL.
        
        Args:
            connection: Objek koneksi MySQL
            
        Returns:
            list: Daftar nama database
        """
        try:
            cursor = connection.cursor()
            cursor.execute("SHOW DATABASES")
            databases = [db[0] for db in cursor.fetchall() 
                        if db[0] not in ['information_schema', 'mysql', 
                                        'performance_schema', 'sys']]
            cursor.close()
            return databases
        except Exception as e:
            st.error(f"Error mendapatkan daftar database: {e}")
            return []
    
    @staticmethod
    def get_all_data_from_database(connection, database):
        """
        Mengambil semua data dari seluruh tabel dalam database MySQL.
        Menggabungkan semua tabel menjadi satu DataFrame.
        
        Args:
            connection: Objek koneksi MySQL
            database: Nama database
            
        Returns:
            pd.DataFrame: DataFrame gabungan dari semua tabel
        """
        try:
            cursor = connection.cursor()
            cursor.execute(f"USE {database}")
            cursor.execute("SHOW TABLES")
            tables = [table[0] for table in cursor.fetchall()]
            cursor.close()
            
            if not tables:
                st.warning(f"Tidak ada tabel ditemukan dalam database {database}")
                return pd.DataFrame()
            
            all_dataframes = []
            table_info = []
            
            for table in tables:
                try:
                    query = f"SELECT * FROM {database}.{table}"
                    df_table = pd.read_sql(query, connection)
                    
                    if not df_table.empty:
                        # Tambahkan kolom untuk menandai asal tabel
                        df_table['source_table'] = table
                        all_dataframes.append(df_table)
                        table_info.append(f"- {table}: {len(df_table)} baris")
                        
                except Exception as e:
                    st.warning(f"Gagal mengambil data dari tabel {table}: {e}")
                    continue
            
            if not all_dataframes:
                st.warning("Tidak ada data yang berhasil diambil dari database")
                return pd.DataFrame()
            
            # Gabungkan semua DataFrame
            combined_df = pd.concat(all_dataframes, ignore_index=True, sort=False)
            
            # Tampilkan informasi tabel yang berhasil digabungkan
            st.success(f"Berhasil menggabungkan data dari {len(all_dataframes)} tabel:")
            for info in table_info:
                st.write(info)
            st.write(f"**Total data gabungan: {len(combined_df)} baris**")
            
            return combined_df
            
        except Exception as e:
            st.error(f"Error mengambil data dari database: {e}")
            return pd.DataFrame()