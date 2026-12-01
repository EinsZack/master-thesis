import matplotlib.pyplot as plt

# Create a figure with no axes
fig, ax = plt.subplots()

# Plot dummy lines to create the legend with matching styles
ax.plot([], [], marker='p', markersize=5, linestyle='-', linewidth=3, color='#ff7f0e', label='FedAVG')
ax.plot([], [], marker='s', markersize=5, linestyle='-', linewidth=3, color='#2ca02c', label='SFL')
ax.plot([], [], marker='v', markersize=5, linestyle='-', linewidth=3, color='#CC6CE7', label='MergeSFL')
ax.plot([], [], marker='*', markersize=5, linestyle='-', linewidth=3, color='#FF00FF', label='GAS')
ax.plot([], [], marker='o', markersize=5, linestyle='-', linewidth=3, color='#1f77b4', label='Fedflas')
ax.plot([], [], marker=None, linestyle='--', linewidth=3, color='#ff7f0e', alpha=0.7, label='FedAVG (min)')
ax.plot([], [], marker=None, linestyle='--', linewidth=3, color='#2ca02c', alpha=0.7, label='SFL (min)')
ax.plot([], [], marker=None, linestyle='--', linewidth=3, color='#FF00FF', alpha=0.7, label='GAS (min)')
ax.plot([], [], marker=None, linestyle='--', linewidth=3, color='#1f77b4', alpha=0.7, label='Fedflas (min)')

# Hide the axes
ax.axis('off')

# Create the legend with specified style
legend = ax.legend(loc='center', fontsize=20, frameon=True, edgecolor='black',
                  labelspacing=0.8, handletextpad=0.5, borderpad=0.8)

# Customize the legend frame
legend.get_frame().set_linewidth(1.5)  # Border thickness
legend.get_frame().set_edgecolor('black')  # Ensure border color
legend.get_frame().set_facecolor('white')  # White background for clarity

# Adjust figure to fit only the legend
fig.tight_layout()

# Save the legend as an image
plt.savefig('legend.png', bbox_inches='tight', transparent=True)
plt.close()