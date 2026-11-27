"""Export manuscript PDFs and companion previews with their registered settings."""

from matplotlib import pyplot as plt


def save_pdf(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", dpi=600)


def save_pdf_png(fig, path):
    save_pdf(fig, path)
    fig.savefig(path.with_suffix(".png"), bbox_inches="tight", dpi=300)
    plt.close(fig)
