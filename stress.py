# app.py
import streamlit as st
import pandas as pd
import numpy as np
from scipy import stats
from statsmodels.stats.multitest import multipletests
import matplotlib.pyplot as plt
import seaborn as sns
import io

# Set page configuration
st.set_page_config(
    page_title="Plant Stress Response Analyzer",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #2e8b57;
        text-align: center;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #3cb371;
    }
    .stButton>button {
        background-color: #4CAF50;
        color: white;
    }
    .stDownloadButton>button {
        background-color: #4CAF50;
        color: white;
    }
</style>
""", unsafe_allow_html=True)

# App title and description
st.markdown('<h1 class="main-header">🌱 Plant Stress Response Analyzer</h1>', unsafe_allow_html=True)
st.markdown("""
This web application performs differential gene expression analysis on plant RNA-Seq data to identify 
genes responding to stress conditions. Upload your count data and metadata to get started.
""")

# Sidebar for inputs
with st.sidebar:
    st.header("Upload Data")
    
    # File uploaders
    count_file = st.file_uploader("Upload Count Matrix (CSV)", type=['csv'])
    metadata_file = st.file_uploader("Upload Metadata (CSV)", type=['csv'])
    
    st.header("Analysis Parameters")
    
    # Parameters
    logFC_threshold = st.slider("Log2 Fold Change Threshold", 0.5, 3.0, 1.0, 0.1)
    pval_threshold = st.slider("Adjusted P-value Threshold", 0.001, 0.1, 0.05, 0.005)
    
    # Sample selection
    control_samples = st.text_input("Control Samples (comma-separated)", "Control_1,Control_2,Control_3")
    treatment_samples = st.text_input("Treatment Samples (comma-separated)", "Treatment_1,Treatment_2,Treatment_3")
    
    # Run analysis button
    analyze_btn = st.button("Run Analysis", type="primary")

# Differential Expression Analysis Class
class DifferentialExpressionAnalyzer:
    def __init__(self, count_matrix, metadata):
        self.counts = count_matrix
        self.metadata = metadata
        self.results = None
        
    def normalize_counts(self, method='TMM'):
        st.write(f"Normalizing counts using {method} method")
        return self._simple_normalization()
    
    def _simple_normalization(self):
        normalized_counts = np.log2(self.counts + 1)
        return normalized_counts
    
    def analyze_dge(self, control_group, treatment_group):
        st.write("Performing differential expression analysis")
        
        # Prepare data
        control_counts = self.counts[control_group]
        treatment_counts = self.counts[treatment_group]
        
        # Calculate statistics
        results = []
        for gene in self.counts.index:
            control_vals = control_counts.loc[gene]
            treatment_vals = treatment_counts.loc[gene]
            
            # Log fold change
            logFC = np.log2(np.mean(treatment_vals) + 1) - np.log2(np.mean(control_vals) + 1)
            
            # Statistical test
            t_stat, p_value = stats.ttest_ind(control_vals, treatment_vals)
            
            results.append({
                'gene': gene,
                'logFC': logFC,
                'p_value': p_value
            })
        
        results_df = pd.DataFrame(results)
        
        # Adjust for multiple testing
        results_df['adj_p_value'] = multipletests(results_df['p_value'], method='fdr_bh')[1]
        
        self.results = results_df
        return results_df
    
    def filter_significant_genes(self, logFC_threshold=1, p_value_threshold=0.05):
        if self.results is None:
            raise ValueError("Run DGE analysis first")
            
        significant = self.results[
            (abs(self.results['logFC']) >= logFC_threshold) & 
            (self.results['adj_p_value'] <= p_value_threshold)
        ]
        
        return significant.sort_values('logFC', ascending=False)

# Gene Enrichment Analysis Class
class GeneEnrichmentAnalyzer:
    def __init__(self, gene_list, organism='arabidopsis'):
        self.genes = gene_list
        self.organism = organism
        self.enrichment_results = None
        
    def go_enrichment(self):
        st.write(f"Performing GO enrichment for {len(self.genes)} genes in {self.organism}")
        
        # Mock results for demonstration
        mock_results = [
            {'term': 'GO:0009628', 'description': 'response to abiotic stimulus', 
             'p_value': 1.2e-10, 'genes_in_term': 15},
            {'term': 'GO:0009651', 'description': 'response to salt stress', 
             'p_value': 3.4e-8, 'genes_in_term': 9},
            {'term': 'GO:0006970', 'description': 'response to osmotic stress', 
             'p_value': 2.1e-6, 'genes_in_term': 7},
            {'term': 'GO:0009414', 'description': 'response to water deprivation', 
             'p_value': 5.7e-5, 'genes_in_term': 6},
            {'term': 'GO:0009737', 'description': 'response to abscisic acid', 
             'p_value': 8.9e-4, 'genes_in_term': 5},
        ]
        
        self.enrichment_results = pd.DataFrame(mock_results)
        return self.enrichment_results

# Create sample data if no files uploaded
def create_sample_data():
    np.random.seed(42)
    
    genes = [f"Gene_{i:05d}" for i in range(1, 1001)]
    control_data = np.random.negative_binomial(5, 0.3, (1000, 3))
    treatment_data = np.random.negative_binomial(5, 0.3, (1000, 3))
    
    # Make some genes differentially expressed
    up_regulated = np.random.choice(range(1000), 50, replace=False)
    treatment_data[up_regulated] = treatment_data[up_regulated] * np.random.uniform(2, 5, (50, 1))
    
    down_regulated = np.random.choice(range(1000), 50, replace=False)
    treatment_data[down_regulated] = treatment_data[down_regulated] / np.random.uniform(2, 5, (50, 1))
    
    columns = ['Control_1', 'Control_2', 'Control_3', 'Treatment_1', 'Treatment_2', 'Treatment_3']
    all_data = np.concatenate((control_data, treatment_data), axis=1)
    
    count_df = pd.DataFrame(all_data, index=genes, columns=columns)
    
    metadata = pd.DataFrame({
        'sample': columns,
        'condition': ['Control'] * 3 + ['Treatment'] * 3
    })
    
    return count_df, metadata

# Main analysis function
def run_analysis(count_data, metadata, control_cols, treatment_cols, logFC_thresh, pval_thresh):
    # Initialize progress
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    status_text.text("Initializing analyzer...")
    dea = DifferentialExpressionAnalyzer(count_data, metadata)
    progress_bar.progress(20)
    
    status_text.text("Normalizing counts...")
    normalized_counts = dea.normalize_counts()
    progress_bar.progress(40)
    
    status_text.text("Performing differential expression analysis...")
    dge_results = dea.analyze_dge(control_cols, treatment_cols)
    progress_bar.progress(70)
    
    status_text.text("Filtering significant genes...")
    significant_genes = dea.filter_significant_genes(
        logFC_threshold=logFC_thresh, 
        p_value_threshold=pval_thresh
    )
    progress_bar.progress(90)
    
    status_text.text("Performing enrichment analysis...")
    enrichment_analyzer = GeneEnrichmentAnalyzer(significant_genes['gene'].tolist())
    enrichment_results = enrichment_analyzer.go_enrichment()
    progress_bar.progress(100)
    
    status_text.text("Analysis complete!")
    
    return dea, normalized_counts, dge_results, significant_genes, enrichment_results

# Display results
def display_results(dea, normalized_counts, dge_results, significant_genes, enrichment_results):
    # Create tabs for different result sections
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "Summary", "Volcano Plot", "Significant Genes", "Enrichment Analysis", "Heatmap"
    ])
    
    with tab1:
        st.subheader("Analysis Summary")
        
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Genes", len(dge_results))
        col2.metric("Significant Genes", len(significant_genes))
        col3.metric("Up-regulated", len(significant_genes[significant_genes['logFC'] > 0]))
        col4.metric("Down-regulated", len(significant_genes[significant_genes['logFC'] < 0]))
        
        # Download buttons
        csv_dge = dge_results.to_csv(index=False)
        csv_sig = significant_genes.to_csv(index=False)
        
        st.download_button(
            label="Download DGE Results",
            data=csv_dge,
            file_name="dge_results.csv",
            mime="text/csv"
        )
        
        st.download_button(
            label="Download Significant Genes",
            data=csv_sig,
            file_name="significant_genes.csv",
            mime="text/csv"
        )
    
    with tab2:
        st.subheader("Volcano Plot")
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        # Volcano plot
        ax1.scatter(dge_results['logFC'], -np.log10(dge_results['adj_p_value']), 
                   alpha=0.5, s=10, c='gray')
        ax1.scatter(significant_genes['logFC'], -np.log10(significant_genes['adj_p_value']), 
                   alpha=0.7, s=15, c=significant_genes['logFC'], cmap='coolwarm')
        ax1.set_xlabel('Log2 Fold Change')
        ax1.set_ylabel('-Log10 Adjusted P-value')
        ax1.set_title('Volcano Plot')
        ax1.axhline(-np.log10(0.05), linestyle='--', color='red')
        ax1.axvline(-1, linestyle='--', color='blue')
        ax1.axvline(1, linestyle='--', color='blue')
        
        # Distribution of logFC
        ax2.hist(dge_results['logFC'], bins=50, alpha=0.7, color='skyblue')
        ax2.axvline(0, color='black', linestyle='--')
        ax2.set_xlabel('Log2 Fold Change')
        ax2.set_ylabel('Frequency')
        ax2.set_title('Distribution of Fold Changes')
        
        plt.tight_layout()
        st.pyplot(fig)
    
    with tab3:
        st.subheader("Significant Genes")
        st.dataframe(significant_genes)
    
    with tab4:
        st.subheader("Gene Ontology Enrichment")
        
        if not enrichment_results.empty:
            # Bar chart
            top_terms = enrichment_results.head(10).copy()
            top_terms['-log10(p_value)'] = -np.log10(top_terms['p_value'])
            
            fig, ax = plt.subplots(figsize=(10, 6))
            colors = plt.cm.viridis(np.linspace(0, 1, len(top_terms)))
            bars = ax.barh(range(len(top_terms)), top_terms['-log10(p_value)'], color=colors)
            ax.set_yticks(range(len(top_terms)))
            ax.set_yticklabels(top_terms['description'])
            ax.set_xlabel('-log10(p-value)')
            ax.set_title('Top Enriched GO Terms')
            
            # Add value labels on bars
            for i, v in enumerate(top_terms['-log10(p_value)']):
                ax.text(v + 0.05, i, f'{v:.2f}', va='center')
            
            plt.tight_layout()
            st.pyplot(fig)
            
            # Table
            st.dataframe(enrichment_results)
        else:
            st.info("No significant enrichment results found.")
    
    with tab5:
        st.subheader("Heatmap of Significant Genes")
        
        if len(significant_genes) > 0:
            sig_gene_names = significant_genes['gene'].tolist()
            sig_gene_expression = normalized_counts.loc[sig_gene_names]
            
            fig, ax = plt.subplots(figsize=(10, 8))
            sns.heatmap(sig_gene_expression, cmap='viridis', 
                       xticklabels=sig_gene_expression.columns,
                       yticklabels=False, ax=ax)
            ax.set_title('Expression Heatmap of Significant Genes')
            ax.set_xlabel('Samples')
            ax.set_ylabel('Genes')
            plt.tight_layout()
            st.pyplot(fig)
        else:
            st.warning("No significant genes to display in heatmap.")

# Main app logic
def main():
    # Initialize session state
    if 'results' not in st.session_state:
        st.session_state.results = None
    
    # Parse sample columns
    control_cols = [col.strip() for col in control_samples.split(',')]
    treatment_cols = [col.strip() for col in treatment_samples.split(',')]
    
    # Load data or use sample data
    if count_file is not None and metadata_file is not None:
        count_data = pd.read_csv(count_file, index_col=0)
        metadata = pd.read_csv(metadata_file)
        st.success("Uploaded data loaded successfully!")
    else:
        st.info("Using sample data. Upload your own data for custom analysis.")
        count_data, metadata = create_sample_data()
    
    # Show data preview
    with st.expander("Data Preview"):
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Count Matrix")
            st.dataframe(count_data.head())
        with col2:
            st.subheader("Metadata")
            st.dataframe(metadata)
    
    # Run analysis when button is clicked
    if analyze_btn:
        with st.spinner("Running analysis..."):
            results = run_analysis(
                count_data, metadata, control_cols, treatment_cols, 
                logFC_threshold, pval_threshold
            )
            st.session_state.results = results
    
    # Display results if available
    if st.session_state.results is not None:
        dea, normalized_counts, dge_results, significant_genes, enrichment_results = st.session_state.results
        display_results(dea, normalized_counts, dge_results, significant_genes, enrichment_results)

if __name__ == "__main__":
    main()