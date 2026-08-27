"""
script to create Spikeinterface/Probeinterface probe file for
Cambridge Neuro ASSY-325D-H7, but two of them

probe map: see .pdf file or https://www.cambridgeneurotech.com/neural-probes/probe-maps

note: double sided probes. Currently no z-dimension specified, but different shank_ids applied to opposite side
--> this will then take different kcoords in kilosort, which then will be sorted separately in newer kilosort4 versions
"""
import spikepipe.probemaps.probe_generator as probegen
import json
import os

PROBE_NAME = '325D-H7_325D-H7'

def main():
    site_xyz = {}
    xspan_btm = 22
    xspan_top = 52
    dz = 25
    nCh = 32

    shank_x_offset = 250 #distance between the two shanks

    site_xyz['B_front'] = probegen.generate_V_sites(bottom_xyz=(0, 0),              num_sites=nCh, dz=dz, spacing_bottom=xspan_btm,spacing_top=xspan_top)
    site_xyz['B_back']  = probegen.generate_V_sites(bottom_xyz=(0, 0),              num_sites=nCh, dz=dz, spacing_bottom=xspan_btm,spacing_top=xspan_top)
    site_xyz['A_front'] = probegen.generate_V_sites(bottom_xyz=(shank_x_offset, 0), num_sites=nCh, dz=dz, spacing_bottom=xspan_btm,spacing_top=xspan_top)
    site_xyz['A_back']  = probegen.generate_V_sites(bottom_xyz=(shank_x_offset, 0), num_sites=nCh, dz=dz, spacing_bottom=xspan_btm,spacing_top=xspan_top)

    #====site ids (copied from probe map file)====
    ids = {}

    ids['B_back'] = [
        95,  # bottom
        64, 94,
        65, 93,
        66, 92,
        67, 91,
        68, 90,
        69, 89,
        70, 88,
        71, 87,
        72, 86,
        73, 85,
        74, 84,
        75, 83,
        76, 82,
        77, 81,
        78, 80,
        79  # top
    ]

    ids['B_front'] = [
        127,  # bottom
        96, 126,
        97, 125,
        98, 124,
        99, 123,
        100, 122,
        101, 121,
        102, 120,
        103, 119,
        104, 118,
        105, 117,
        106, 116,
        107, 115,
        108, 114,
        109, 113,
        110, 112,
        111  # top
    ]

    ids['A_back'] = [
        63,  # bottom
        32, 62,
        33, 61,
        34, 60,
        35, 59,
        36, 58,
        37, 57,
        38, 56,
        39, 55,
        40, 54,
        41, 53,
        42, 52,
        43, 51,
        44, 50,
        45, 49,
        46, 48,
        47  # top
    ]

    ids['A_front'] = [
        31,  # bottom
        0, 30,
        1, 29,
        2, 28,
        3, 27,
        4, 26,
        5, 25,
        6, 24,
        7, 23,
        8, 22,
        9, 21,
        10, 20,
        11, 19,
        12, 18,
        13, 17,
        14, 16,
        15  # top
    ]


    # order (arbitrary) in list: B_front, B_back, A_front, A_back

    shank_sites = [site_xyz['B_front'], site_xyz['B_back'], site_xyz['A_front'], site_xyz['A_back']]
    shank_site_ids = [ids['B_front'], ids['B_back'], ids['A_front'], ids['A_back']]

    shank_sites, shank_site_ids = probegen.duplicate_probe(shank_sites, shank_site_ids, x_offset=500)

    probegen.check_channel_ids(shank_site_ids)


    shank_template = {'ndim': 2,
                      'si_units': 'um',
                      'annotations': {'model_name': 'ASSY-325D-H7',
                                      'manufacturer': 'cambridgeneurotech'},
                      'contact_shape_params': {'width': 11, 'height': 15},
                      'contact_shapes': 'rect'}




    probe = {'probes': [probegen.form_si_probe(shank_sites, shank_site_ids, shank_template)]}
            #form_si_probe automatically assigns shank_id (by index in list)

    fn = PROBE_NAME + '.json'
    fn = os.path.join('../spikeface', fn)

    with open(fn, 'w') as f:
        json.dump(probe, f, indent=4)
    pass


if __name__ == "__main__":
    main()