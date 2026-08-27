TODO: update to reflect newest template

each set of recordings (e.g. an experiment of multiple animals) should have a recording.keys csv stored together
with the data on the server. see recording_keys_template.csv

each row corresponds to one set data to be spikesorted, contains metadata required to load the recording correctly
using spikeinterface. We use spikepipe.core.loaders.read_oephys() to wrap spikeinterface's read_openephys()


"one data set to be sorted":

* e.g. a separate recording session on the same day
* a separate probe (different stream_id)
  * e.g. Neuropixels treats separate probes on the same headstage with different stream ids (?)
  * but our dual Cambridge implants are treated as part of the same stream

stream_id, typically:
* 0: the actual recording
* 1: auxillary channels

Openephys full paths are typically:
session_date/Record Node 10x/experiment_name/recording_name
e.g. "2025-09-30_14-28-15\Record Node 101\experiment1\recording1"

within the same session, stopping/restarting recording increments either experiment_name or recording_name



just provide the session folder e.g. "2025-09-30_14-28-15"
SE's read_openephys  finds the Record Node automatically from this session folder (unless there is more than one)

**experiment_name**: needs to be specified as a string. usually starts from 1 and increments e.g. experiment1

**recording_name**: does not need to be specified. This shows up as different *segments* in spikeinterface's recording object.
Number of segments can be accessed with object.get_num_segments()




