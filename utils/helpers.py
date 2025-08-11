import streamlit as st

def create_default_dimension_mapping():
    """
    Membuat pemetaan dimensi default untuk PMT.
    
    Returns:
        dict: Pemetaan default indikator ke dimensi
    """
    return {
        # Contoh pemetaan dimensi
        'kondisi_atap': 'Perumahan',
        'kondisi_dinding': 'Perumahan',
        'kondisi_lantai': 'Perumahan',
        'sumber_air': 'Sanitasi & Air',
        'jenis_toilet': 'Sanitasi & Air',
        'sumber_listrik': 'Energi & Listrik',
        'bahan_bakar': 'Energi & Listrik',
        'jaminan_kesehatan': 'Kesehatan',
        'pendidikan_kk': 'Pendidikan & Pekerjaan',
        'pekerjaan_kk': 'Pendidikan & Pekerjaan',
        # Tambahkan indikator lain sesuai kebutuhan
    }

def create_default_score_mapping():
    """
    Membuat pemetaan skor default untuk PMT.
    
    Returns:
        dict: Pemetaan default nilai indikator ke skor
    """
    return {
        # Contoh pemetaan skor
        'kondisi_atap': {
            'Genteng': 1,
            'Seng': 3,
            'Asbes': 3,
            'Rumbia': 5
        },
        'sumber_air': {
            'PDAM': 1,
            'Sumur Bor': 1,
            'Sumur Gali': 3,
            'Mata Air': 3,
            'Air Hujan': 5
        },
        # Tambahkan indikator lain sesuai kebutuhan
    }

@st.cache_data(ttl=3600)
def get_cached_dimension_mapping():
    """
    Mendapatkan pemetaan dimensi dengan caching.
    
    Returns:
        dict: Pemetaan dimensi yang di-cache
    """
    return create_default_dimension_mapping()

@st.cache_data(ttl=3600)
def get_cached_score_mapping():
    """
    Mendapatkan pemetaan skor dengan caching.
    
    Returns:
        dict: Pemetaan skor yang di-cache
    """
    return create_default_score_mapping()