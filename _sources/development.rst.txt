Development
===========

As an open-source project by researchers for researchers, we highly welcome
any contribution!

What to contribute
------------------

Fix bugs and propose features
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Submit a pull request on `GitHub`_. For a bug fix, include the madmom-plus version, the steps to reproduce the problem, and the expected and observed results. For a new feature, explain its purpose and include an example.

.. _write_documentation:

Write documentation
~~~~~~~~~~~~~~~~~~~

Whenever you find something not explained well, misleading or just wrong,
please update it! The *Edit on GitHub* link on the top right of every
documentation page will help you to quickly locate the origin of any text.

How to contribute
-----------------

Edit on GitHub
~~~~~~~~~~~~~~

As a very easy way of just fixing issues in the documentation, use the *Edit
on GitHub* link on the top right of a documentation page to open the corresponding source file in GitHub, then click the *Edit this file* link to edit the file in your browser
and send us a Pull Request.

For any more substantial changes, please follow the steps below.

Fork the project
~~~~~~~~~~~~~~~~

First, fork the project on `GitHub`_.

Then, follow the :doc:`general installation instructions <installation>` and,
more specifically, the :ref:`installation from source <install_from_source>`.
Please note that you should clone from your fork instead. See :doc:`installation` for unit and module doctest commands, including compiled modules.

Documentation
~~~~~~~~~~~~~

The documentation is generated with `Sphinx
<https://www.sphinx-doc.org/>`_. With madmom-plus installed, run the following commands from the repository root::

    python -m pip install -r docs/requirements.txt
    sphinx-build -W -b html docs docs/_build/html

Afterwards, open ``docs/_build/html/index.html`` to view the documentation for comparison with the `upstream madmom documentation <http://madmom.readthedocs.org/>`_. If you
changed a lot and seem to get misleading error messages or warnings, run
``sphinx-build -E -W -b html docs docs/_build/html`` to force Sphinx to recreate all files from scratch.

When writing docstrings, follow existing documentation as much as possible to
ensure consistency throughout the library. For additional information on the
syntax and conventions used, please refer to the following documents:

* `reStructuredText Primer <https://www.sphinx-doc.org/en/master/usage/restructuredtext/basics.html>`_
* `Sphinx reST markup constructs <https://www.sphinx-doc.org/en/master/usage/restructuredtext/index.html>`_
* `A Guide to NumPy/SciPy Documentation
  <https://numpydoc.readthedocs.io/en/latest/format.html>`_


.. _GitHub: https://github.com/karimkfoure/madmom-plus

The `upstream madmom mailing list <https://groups.google.com/d/forum/madmom-users>`_ contains discussions about the original library.
