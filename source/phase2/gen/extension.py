"""Additional diagnostics chosen following the one-coordinate screen."""
from matrix import cell
def more(stage):
    if stage=='grip':
        for angle in (-30,-18,-10,-4,4,10,18): yield cell(10021,'thumb',angle,32)
    elif stage=='clearance':
        for x in (24,16,21):
            yield cell(10021,'base' if x==16 else 'diameter',0 if x==16 else x,32,
                       'C B A',tag='clear',traces=1)
    else:
        from extra import schedule
        yield from schedule(stage)
