import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve

def plot_calibration(y_true, y_prob, title="Calibration Curve"):
    prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=10, strategy='quantile')
    plt.figure()
    plt.plot(prob_pred, prob_true, marker='o', linewidth=1)
    plt.plot([0,1],[0,1], linestyle='--')
    plt.title(title)
    plt.xlabel('Predicted probability')
    plt.ylabel('Observed frequency')
    plt.tight_layout()
    return plt.gcf()
