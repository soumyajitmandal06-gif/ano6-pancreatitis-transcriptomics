import networkx as nx
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

def plot_causal_network():
    # 1. Initialize Directed Graph
    G = nx.DiGraph()

    # 2. Define Network Tiers and Node Positions (X, Y coordinates)
    # Left-to-Right layout forces a chronological biological signaling cascade
    positions = {
        # Tier 1: Upstream Motif-Backed Drivers
        'Rela': (0, 3),
        'Atf6b': (0, 2),
        'Elf4': (0, 1),
        'Pml': (0, 0),
        
        # Tier 2: The Membrane Sensor
        'Ano6': (1, 1.5),
        
        # Tier 3: The EMT Mediators
        'Klf6': (2, 2.5),
        'Zeb2': (2, 0.5),
        
        # Tier 4: The ADM Structural Targets
        'Krt19': (3, 2),
        'Reg3g': (3, 1)
    }

    # Add nodes to graph
    G.add_nodes_from(positions.keys())

    # 3. Define the Edges (Source, Target, Weight, Color)
    # Weights dictate line thickness. Colors dictate activation (Green) vs Repression (Red)
    edges = [
        # Upstream -> Ano6 (Based on your earlier Knockdown simulation deltas)
        ('Rela', 'Ano6', {'weight': 2.0, 'color': '#2ca02c'}),  # Positive driver
        ('Atf6b', 'Ano6', {'weight': 2.0, 'color': '#d62728'}), # Repressor (KO increased Ano6)
        ('Elf4', 'Ano6', {'weight': 2.0, 'color': '#2ca02c'}),  # Positive driver
        ('Pml', 'Ano6', {'weight': 2.0, 'color': '#2ca02c'}),   # Positive driver
        
        # Ano6 -> Mediators (Signal Transduction)
        ('Ano6', 'Klf6', {'weight': 4.0, 'color': '#7f7f7f'}),  # Neutral gray (transduction)
        ('Ano6', 'Zeb2', {'weight': 4.0, 'color': '#7f7f7f'}),
        
        # Mediators -> Targets (Based on Exact Causal Mediation Weights)
        ('Klf6', 'Krt19', {'weight': 9.81, 'color': '#2ca02c'}),  # Massive Accelerator
        ('Klf6', 'Reg3g', {'weight': 14.52, 'color': '#2ca02c'}), # Massive Accelerator
        ('Zeb2', 'Krt19', {'weight': 1.83, 'color': '#d62728'}),  # Brake/Repressor
        ('Zeb2', 'Reg3g', {'weight': 0.74, 'color': '#d62728'})   # Brake/Repressor
    ]
    
    G.add_edges_from((u, v, d) for u, v, d in edges)

    # 4. Canvas Setup
    fig, ax = plt.subplots(figsize=(12, 8), facecolor='white')
    ax.margins(0.15)
    
    # 5. Extract Edge Attributes for Drawing
    edge_colors = [G[u][v]['color'] for u, v in G.edges()]
    # Scale down the massive Klf6 weights slightly so they don't visually swallow the graph
    edge_widths = [min(G[u][v]['weight'] * 0.8, 8.0) for u, v in G.edges()]

    # 6. Draw the Network Components
    # Draw Edges with arrowheads
    nx.draw_networkx_edges(
        G, positions, 
        edge_color=edge_colors, 
        width=edge_widths, 
        arrowsize=20, 
        arrowstyle='-|>', 
        connectionstyle="arc3,rad=0.05", # Slight curve for readability
        ax=ax
    )

    # Node styling by biological function
    node_colors = []
    for node in G.nodes():
        if node in ['Rela', 'Atf6b', 'Elf4', 'Pml']: node_colors.append('#aec7e8') # Upstream TFs
        elif node == 'Ano6': node_colors.append('#ffbb78') # Sensor
        elif node in ['Klf6', 'Zeb2']: node_colors.append('#c5b0d5') # Mediators
        else: node_colors.append('#98df8a') # ADM Targets

    # Draw Nodes
    nx.draw_networkx_nodes(
        G, positions, 
        node_size=3500, 
        node_color=node_colors, 
        edgecolors='black', 
        linewidths=1.5,
        ax=ax
    )

    # Draw Labels (Arial/Helvetica style for publications)
    nx.draw_networkx_labels(
        G, positions, 
        font_size=11, 
        font_family="sans-serif", 
        font_weight="bold",
        ax=ax
    )

    # 7. Add Custom Legends
    legend_elements = [
        mpatches.Patch(color='#aec7e8', label='Upstream Stress Regulators'),
        mpatches.Patch(color='#ffbb78', label='Ano6 (Sensor / Transducer)'),
        mpatches.Patch(color='#c5b0d5', label='EMT Master Mediators'),
        mpatches.Patch(color='#98df8a', label='ADM Structural Targets'),
        mpatches.Patch(color='#2ca02c', label='Positive Activation (Thickness = Strength)'),
        mpatches.Patch(color='#d62728', label='Negative Repression'),
        mpatches.Patch(color='#7f7f7f', label='Intracellular Signal Transduction')
    ]
    ax.legend(handles=legend_elements, loc='upper left', fontsize=10, frameon=False)

    # 8. Final Formatting
    plt.title("Bipartite Causal Regulatory Architecture of Ano6 in ADM", 
              fontsize=16, fontweight='bold', pad=20)
    plt.axis('off')
    plt.tight_layout()
    
    # Save high-res for manuscript
    plt.savefig("Ano6_Causal_Network.png", dpi=300, bbox_inches='tight')
    print("Network graph saved successfully as 'Ano6_Causal_Network.png'")
    plt.show()

if __name__ == "__main__":
    plot_causal_network()