# Replaces the random uuid litert_lm_builder writes into a .litertlm's system metadata with
# one derived from the bundle's own bytes, so the same inputs give the same file. The uuid
# is a 36-character flatbuffer string: overwriting it in place moves no offset.
# Usage: fix_uuid.py BUNDLE
import hashlib
import re
import sys
import uuid

path = sys.argv[1]
data = bytearray(open(path, "rb").read())
header = bytes(data[:16384])
found = [m.start() for m in re.finditer(rb"[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}", header)]
if len(found) != 1:
    sys.exit(f"expected one uuid in the bundle's header, found {len(found)}")
at = found[0]
data[at : at + 36] = b"0" * 36
fixed = str(uuid.uuid5(uuid.NAMESPACE_URL, "barz:" + hashlib.sha256(data).hexdigest())).encode()
data[at : at + 36] = fixed
open(path, "wb").write(data)
print(f"uuid set to {fixed.decode()}")
