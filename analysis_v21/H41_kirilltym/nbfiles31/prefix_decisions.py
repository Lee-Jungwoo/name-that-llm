"""Decision rules for the two variants which use the selected rows' likelihood."""

import numpy as np


def fable_return(base, post, labels):
    glm = [labels.index("glm-5.3"), labels.index("glm-5.3-flash")]
    return np.isin(base.argmax(1), glm) & (~np.isin(post.argmax(1), glm))