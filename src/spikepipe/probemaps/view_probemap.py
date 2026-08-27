#TODO: UNFINISHED

import probeinterface.plotting as piplot
import probeinterface as pi


def main(probe_name):
    fn = probe_name+ '.json'

    probegrp = pi.read_probeinterface(fn)
    piplot.plot_probe(probegrp.probes[0])

if __name__ == "__main__":
    probe_name = 'ASSY-325D-H7'
    main(probe_name)