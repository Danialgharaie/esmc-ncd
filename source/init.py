import sys,json,inspect
sys.path.insert(0,'pyncd')
import construction_helpers as ch
import data_structure.Category as cat
import data_structure.Numeric as nm
import data_structure.Operators as ops
import data_transfer.term_json as tj
from websocket_transfer.auxiliary_information import auxiliary_information
from websocket_transfer.send_morphism import to_morphism
