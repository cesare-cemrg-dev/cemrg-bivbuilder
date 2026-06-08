"""
Created on Mon Feb 10 08:57:45 2025

@author: aq22
"""

# ==============================================================================
"""
    Parser for cvi42 exported xml files.
    This parser searches for dicom UIDs in the xml file, extract the contour
    point coordinates and save them in a pickle file for each image slice.
    """
import logging
import os
import glob
import pickle
import numpy as np
from xml.dom import minidom

from cemrg_bivbuilder.config import build_arg_parser, subject_from_args

from pycemrg.core.logs import setup_logging
setup_logging()
logger = logging.getLogger("ExtractCVI42WSXFiles")


def keepElementNodes(nodes):
    """ Get the element nodes """
    nodes2 = []
    for node in nodes:
        if node.nodeType == node.ELEMENT_NODE:
            nodes2 += [node]
    return nodes2


def parseContours(node):
    """
        Parse a Contours object. Each Contours object may contain several contours.
        We first parse the contour name, then parse the points and pixel size.
        """
    contours = {}
    for child in keepElementNodes(node.childNodes):
        contour_name = child.getAttribute('Hash:key')
        sub = 1
        points = []
        for child2 in keepElementNodes(child.childNodes):
            if child2.getAttribute('Hash:key') == 'Points':
                points = []
                for child3 in keepElementNodes(child2.childNodes):
                    x = float(child3.getElementsByTagName('Point:x')[0].firstChild.data)
                    y = float(child3.getElementsByTagName('Point:y')[0].firstChild.data)
                    points += [[x, y]]
            if child2.getAttribute('Hash:key') == 'SubpixelResolution':
                sub = int(child2.firstChild.data)
        points = np.array(points)
        points /= sub
        contours[contour_name] = points
    return contours


def traverseNode(node, uid_contours):
    """ Traverse the nodes """
    child = node.firstChild
    while child:
        if child.nodeType == child.ELEMENT_NODE:
            # This is where the information for each dicom file starts
            if child.getAttribute('Hash:key') == 'ImageStates':
                for child2 in keepElementNodes(child.childNodes):
                    # UID for the dicom file
                    uid = child2.getAttribute('Hash:key')
                    for child3 in keepElementNodes(child2.childNodes):
                        if child3.getAttribute('Hash:key') == 'Contours':
                            contours = parseContours(child3)
                            if contours:
                                uid_contours[uid] = contours
        traverseNode(child, uid_contours)
        child = child.nextSibling


def parseFile(xml_name, output_dir):
    """ Parse a cvi42 xml file """
    dom = minidom.parse(xml_name)
    #logger.info((dom.ELEMENT_NODE.imag))
    uid_contours = {}
    traverseNode(dom, uid_contours)

    # Save the contours for each dicom file
    for uid, contours in uid_contours.items():
        with open(os.path.join(output_dir, '{0}.pickle'.format(uid)), 'wb') as f:
            pickle.dump(contours, f)

############################ extract files and save in pickle###

def main(subj):
    cvi42wsx_dir = subj.paths.contours_dir
    pickle_root = subj.paths.pickle_dir
    logger.info(f"Extracting contours from {cvi42wsx_dir} to {pickle_root}")

    if not cvi42wsx_dir.exists():
        raise FileNotFoundError(f"CVI42 cvi42wsx directory not found: {cvi42wsx_dir}")

    pathdata = glob.glob(os.path.join(str(cvi42wsx_dir), '*.cvi42wsx'))
    for i, pathfile in enumerate(pathdata):
        logger.info(f"Processing file {i + 1}/{len(pathdata)}")
        sp = os.path.basename(pathfile)
        output_dir = os.path.join(str(pickle_root), sp)
        os.makedirs(output_dir, exist_ok=True)
        parseFile(pathfile, output_dir)


if __name__ == "__main__":
    parser = build_arg_parser(
        "Parse CVI42 cvi42wsx XML files into per-UID contour pickles."
    )
    main(subject_from_args(parser.parse_args()))