"""The existing online EM controller used as a declared common prefix."""
from experiments.em_sixian_occlusion.controller import EMController


class CommonApproach(EMController):
    """No recorded EM future is accepted; every plan uses current observations."""
    protocol='ONLINE_EM_COMMON_APPROACH_V1'
